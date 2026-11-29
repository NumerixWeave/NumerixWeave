"""Uniform 1→8 mid-edge refinement for Abaqus .inp meshes.

Splits every C3D8/C3D8R/C3D8RH hex into 8 sub-hexes via mid-edge,
face-center, and body-center nodes. Surface quads (CAX4*/CPS4*/S4*) are
refined 1→4 with shared edge midpoints. NSETs are propagated by parent-
membership rule (a new node joins NSET X iff all its parent corners are
in X). ELSETs are propagated by parent-child element mapping.

CLI:
    uv run python tools/refine_hex_inp.py <input.inp> <output.inp>

Notes
-----
* Hex sub-cell node ordering preserves the parent's bottom-CCW/top-CCW
  convention so child Jacobians have the same sign as the parent.
* Quad refinement uses face-centroid + edge midpoints; if a quad sits on
  a hex face the shared midpoint IDs come from the hex refinement cache.
* Both element-section headers (CAX4* and C3D8*) are preserved verbatim
  so meshio readers downstream see the same element types, just more of
  them.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
HEX_TYPES = {"C3D8", "C3D8R", "C3D8RH", "C3D8H", "C3D8I"}
QUAD_TYPES = {"CAX4", "CAX4P", "CAX4R", "CPS4", "CPS4R", "S4", "S4R", "SFM3D4"}


@dataclass
class Mesh:
    heading: list[str] = field(default_factory=list)
    nodes: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    # element_type -> list of (id, [node ids])
    hex_blocks: list[tuple[str, list[tuple[int, list[int]]]]] = field(default_factory=list)
    quad_blocks: list[tuple[str, list[tuple[int, list[int]]]]] = field(default_factory=list)
    other_blocks: list[tuple[str, list[tuple[int, list[int]]]]] = field(default_factory=list)
    elsets: list[tuple[str, list[int]]] = field(default_factory=list)
    nsets: list[tuple[str, list[int]]] = field(default_factory=list)


def _is_keyword(line: str) -> bool:
    """True iff ``line`` is an Abaqus keyword line (``*KEYWORD``).

    Abaqus distinguishes:
    * ``*KEYWORD`` (single asterisk + letter) -- starts a new block, ends
      the current one.
    * ``**comment`` (double asterisk) -- a comment.  These can appear
      anywhere, including inside data blocks, and must NOT be treated as
      block terminators.

    Keep ``**comment`` distinct from real keyword terminators; see
    lesson L014.
    """
    return line.startswith("*") and not line.startswith("**")


def _ints_from(lines: list[str], start: int) -> tuple[list[int], int]:
    """Read comma-separated integers until the next Abaqus keyword.

    Blank lines and ``**`` comment lines are skipped (per Abaqus
    syntax).  Terminates on the first real ``*KEYWORD`` line.
    """
    vals: list[int] = []
    i = start
    while i < len(lines):
        ln = lines[i].strip()
        if not ln or ln.startswith("**"):
            i += 1
            continue
        if _is_keyword(ln):
            break
        for tok in ln.split(","):
            tok = tok.strip()
            if tok:
                vals.append(int(tok))
        i += 1
    return vals, i


def _parse_generate_lines(lines: list[str], start: int) -> tuple[list[int], int]:
    """Expand ``*ELSET, GENERATE`` / ``*NSET, GENERATE`` data blocks.

    Each data line carries ``start, end[, step]`` (step defaults to 1).
    The expanded range is *inclusive* of ``end`` per Abaqus semantics.
    Multiple data lines may appear under a single ``GENERATE`` header,
    and each can have its own step.  Comment / blank lines are skipped
    in the same way as :func:`_ints_from`.
    """
    vals: list[int] = []
    i = start
    while i < len(lines):
        ln = lines[i].strip()
        if not ln or ln.startswith("**"):
            i += 1
            continue
        if _is_keyword(ln):
            break
        parts = [int(p) for p in ln.split(",") if p.strip()]
        if len(parts) >= 2:
            start_val = parts[0]
            end_val = parts[1]
            step_val = parts[2] if len(parts) > 2 else 1
            vals.extend(range(start_val, end_val + 1, step_val))
        i += 1
    return vals, i


def parse_inp(path: Path) -> Mesh:
    mesh = Mesh()
    lines = path.read_text().splitlines()
    i = 0
    # heading -- everything before the first real keyword.  Pre-``*HEADING``
    # ``**`` comments and blank lines are retained verbatim so round-trip
    # writes preserve them.
    while i < len(lines) and not _is_keyword(lines[i]):
        mesh.heading.append(lines[i])
        i += 1
    while i < len(lines):
        ln = lines[i].strip()
        if not ln or ln.startswith("**"):
            i += 1
            continue
        if ln.upper().startswith("*HEADING"):
            i += 1
            while i < len(lines) and not _is_keyword(lines[i]):
                mesh.heading.append(lines[i])
                i += 1
            continue
        if ln.upper().startswith("*NODE"):
            i += 1
            while i < len(lines) and not _is_keyword(lines[i]):
                cur = lines[i].strip()
                if not cur or cur.startswith("**"):
                    i += 1
                    continue
                parts = [p.strip() for p in cur.split(",")]
                nid = int(parts[0])
                x, y, z = (float(parts[1]), float(parts[2]), float(parts[3]))
                mesh.nodes[nid] = (x, y, z)
                i += 1
            continue
        if ln.upper().startswith("*ELEMENT"):
            # parse "TYPE=..." token, case-insensitive
            m = re.search(r"TYPE\s*=\s*([A-Za-z0-9]+)", ln, re.IGNORECASE)
            etype = m.group(1).upper() if m else "UNKNOWN"
            i += 1
            elems: list[tuple[int, list[int]]] = []
            while i < len(lines) and not _is_keyword(lines[i]):
                cur = lines[i].strip()
                if not cur or cur.startswith("**"):
                    i += 1
                    continue
                parts = [int(p) for p in cur.split(",") if p.strip()]
                elems.append((parts[0], parts[1:]))
                i += 1
            if etype in HEX_TYPES:
                mesh.hex_blocks.append((etype, elems))
            elif etype in QUAD_TYPES:
                mesh.quad_blocks.append((etype, elems))
            else:
                mesh.other_blocks.append((etype, elems))
            continue
        if ln.upper().startswith("*ELSET"):
            m = re.search(r"ELSET\s*=\s*([^,\s]+)", ln, re.IGNORECASE)
            # Strip surrounding quotes -- some pre-processors emit
            # ``ELSET="my_set"``.  Same applies to ``*NSET`` below.
            name = m.group(1).strip("\"'") if m else "unnamed"
            if "GENERATE" in ln.upper():
                vals, i = _parse_generate_lines(lines, i + 1)
            else:
                vals, i = _ints_from(lines, i + 1)
            mesh.elsets.append((name, vals))
            continue
        if ln.upper().startswith("*NSET"):
            m = re.search(r"NSET\s*=\s*([^,\s]+)", ln, re.IGNORECASE)
            name = m.group(1).strip("\"'") if m else "unnamed"
            if "GENERATE" in ln.upper():
                vals, i = _parse_generate_lines(lines, i + 1)
            else:
                vals, i = _ints_from(lines, i + 1)
            mesh.nsets.append((name, vals))
            continue
        # unknown keyword line: skip it and any continuation
        i += 1
    return mesh


# ---------------------------------------------------------------------------
# Refinement
# ---------------------------------------------------------------------------
# Hex8 corner indexing (Abaqus / meshio convention):
#   bottom face CCW (viewed from outside the element, i.e. from -z): 0,1,2,3
#   top face matching ordering: 4,5,6,7
HEX_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),  # bottom
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),  # top
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),  # vertical
]
HEX_FACES = [
    (0, 1, 2, 3),  # bottom (z-)
    (4, 5, 6, 7),  # top    (z+)
    (0, 1, 5, 4),  # front  (y-)
    (1, 2, 6, 5),  # right  (x+)
    (2, 3, 7, 6),  # back   (y+)
    (3, 0, 4, 7),  # left   (x-)
]
# Eight sub-hex node lists indexed by parent-corner anchor.
# Each entry is a list of 8 indices into the 27-node template:
#   0..7   = parent corners
#   8..19  = edge midpoints (order matching HEX_EDGES above)
#   20..25 = face centers (order matching HEX_FACES above)
#   26     = body center
HEX_CHILD_LOCAL = [
    [0, 8, 20, 11, 16, 22, 26, 25],  # anchored at corner 0
    [8, 1, 9, 20, 22, 17, 23, 26],  # anchored at corner 1
    [20, 9, 2, 10, 26, 23, 18, 24],  # anchored at corner 2
    [11, 20, 10, 3, 25, 26, 24, 19],  # anchored at corner 3
    [16, 22, 26, 25, 4, 12, 21, 15],  # anchored at corner 4
    [22, 17, 23, 26, 12, 5, 13, 21],  # anchored at corner 5
    [26, 23, 18, 24, 21, 13, 6, 14],  # anchored at corner 6
    [25, 26, 24, 19, 15, 21, 14, 7],  # anchored at corner 7
]
# Verify each sub-hex preserves the parent's bottom-CCW/top-CCW orientation.

QUAD_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0)]
QUAD_CHILD_LOCAL = [
    [0, 4, 8, 7],
    [4, 1, 5, 8],
    [8, 5, 2, 6],
    [7, 8, 6, 3],
]  # 0..3 corners, 4..7 edge midpoints, 8 center


@dataclass
class Refiner:
    mesh: Mesh
    new_nodes: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    # Cached new-node ids by canonical key (frozenset of parent corner ids)
    midnode_by_parents: dict[frozenset[int], int] = field(default_factory=dict)
    # Reverse mapping: new node id -> set of parent corner ids (for NSET propagation)
    new_node_parents: dict[int, frozenset[int]] = field(default_factory=dict)
    next_node_id: int = 0
    next_elem_id: int = 0
    parent_to_children: dict[int, list[int]] = field(default_factory=dict)

    def init_ids(self) -> None:
        self.next_node_id = max(self.mesh.nodes) + 1
        all_eids: list[int] = []
        for _, elems in self.mesh.hex_blocks + self.mesh.quad_blocks + self.mesh.other_blocks:
            all_eids.extend(e[0] for e in elems)
        self.next_elem_id = (max(all_eids) if all_eids else 0) + 1

    def _midnode(self, parent_corners: tuple[int, ...]) -> int:
        key = frozenset(parent_corners)
        nid = self.midnode_by_parents.get(key)
        if nid is not None:
            return nid
        # Geometric centroid of the parent corners
        coords = [self.mesh.nodes[p] for p in parent_corners]
        cx = sum(c[0] for c in coords) / len(coords)
        cy = sum(c[1] for c in coords) / len(coords)
        cz = sum(c[2] for c in coords) / len(coords)
        nid = self.next_node_id
        self.next_node_id += 1
        self.new_nodes[nid] = (cx, cy, cz)
        self.midnode_by_parents[key] = nid
        self.new_node_parents[nid] = key
        return nid

    def _hex_template(self, corners: list[int]) -> list[int]:
        """Build the 27 node-IDs for a refined hex (8 corners + 12 edges + 6 faces + 1 body)."""
        nodes = list(corners)  # 0..7
        for a, b in HEX_EDGES:  # 8..19
            nodes.append(self._midnode((corners[a], corners[b])))
        for f in HEX_FACES:  # 20..25
            nodes.append(self._midnode(tuple(corners[k] for k in f)))
        nodes.append(self._midnode(tuple(corners)))  # 26
        return nodes

    def _quad_template(self, corners: list[int]) -> list[int]:
        nodes = list(corners)  # 0..3
        for a, b in QUAD_EDGES:  # 4..7
            nodes.append(self._midnode((corners[a], corners[b])))
        nodes.append(self._midnode(tuple(corners)))  # 8
        return nodes

    def refine(self) -> Mesh:
        self.init_ids()
        out = Mesh()
        out.heading = [*self.mesh.heading, "** refined 1->8 by tools/refine_hex_inp.py"]
        out.nodes = dict(self.mesh.nodes)

        # Refine hex blocks (each hex -> 8 sub-hexes)
        for etype, elems in self.mesh.hex_blocks:
            new_elems: list[tuple[int, list[int]]] = []
            for eid, conn in elems:
                template = self._hex_template(conn)
                children: list[int] = []
                for local_ids in HEX_CHILD_LOCAL:
                    child_conn = [template[k] for k in local_ids]
                    cid = self.next_elem_id
                    self.next_elem_id += 1
                    new_elems.append((cid, child_conn))
                    children.append(cid)
                self.parent_to_children[eid] = children
            out.hex_blocks.append((etype, new_elems))

        # Refine quad blocks (each quad -> 4 sub-quads)
        for etype, elems in self.mesh.quad_blocks:
            new_elems: list[tuple[int, list[int]]] = []
            for eid, conn in elems:
                template = self._quad_template(conn)
                children: list[int] = []
                for local_ids in QUAD_CHILD_LOCAL:
                    child_conn = [template[k] for k in local_ids]
                    cid = self.next_elem_id
                    self.next_elem_id += 1
                    new_elems.append((cid, child_conn))
                    children.append(cid)
                self.parent_to_children[eid] = children
            out.quad_blocks.append((etype, new_elems))

        # Carry through any element block we don't know how to refine, unchanged
        out.other_blocks = [(t, list(es)) for t, es in self.mesh.other_blocks]

        # Pour new nodes into output
        for nid, coord in self.new_nodes.items():
            out.nodes[nid] = coord

        # Propagate NSETs: a new node lying entirely on an NSET-defined surface
        # (i.e. every parent corner is in the set) joins that set.
        for name, members in self.mesh.nsets:
            mset = set(members)
            for nid, parents in self.new_node_parents.items():
                if parents.issubset(mset):
                    mset.add(nid)
            out.nsets.append((name, sorted(mset)))

        # Propagate ELSETs: each parent element id expands to its 8 (or 4) children.
        for name, members in self.mesh.elsets:
            new_members: list[int] = []
            for eid in members:
                kids = self.parent_to_children.get(eid)
                new_members.extend(kids if kids is not None else [eid])
            out.elsets.append((name, sorted(new_members)))

        return out


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def _write_ints(out_lines: list[str], values: list[int], per_line: int = 8) -> None:
    for i in range(0, len(values), per_line):
        chunk = values[i : i + per_line]
        out_lines.append(",".join(str(v) for v in chunk))


def write_inp(mesh: Mesh, path: Path) -> None:
    out: list[str] = []
    if mesh.heading:
        out.append("*HEADING")
        # Write the entire captured heading verbatim.  Earlier code used a
        # max-of-non-empty-line-count slice which silently truncated any
        # heading containing blank or comment lines (e.g. our own
        # ``** refined ...`` note inside an existing ``*HEADING`` block).
        out.extend(mesh.heading)
    else:
        out.append("*HEADING")
        out.append("refined")
    out.append("*NODE")
    for nid in sorted(mesh.nodes):
        x, y, z = mesh.nodes[nid]
        out.append(f"{nid}, {x:.16e}, {y:.16e}, {z:.16e}")
    for etype, elems in mesh.quad_blocks + mesh.hex_blocks + mesh.other_blocks:
        out.append(f"*ELEMENT, TYPE={etype}")
        for eid, conn in elems:
            out.append(",".join(str(v) for v in [eid, *conn]))
    for name, members in mesh.elsets:
        out.append(f"*ELSET, ELSET={name}")
        _write_ints(out, members)
    for name, members in mesh.nsets:
        out.append(f"*NSET, NSET={name}")
        _write_ints(out, members)
    path.write_text("\n".join(out) + "\n")


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args(argv)

    mesh = parse_inp(args.input)
    n_hex = sum(len(es) for _, es in mesh.hex_blocks)
    n_quad = sum(len(es) for _, es in mesh.quad_blocks)
    print(f"input : {args.input}")
    print(f"  nodes : {len(mesh.nodes)}")
    print(f"  hex   : {n_hex}    (x8 -> {n_hex * 8})")
    print(f"  quad  : {n_quad}   (x4 -> {n_quad * 4})")
    print(f"  nsets : {len(mesh.nsets)}, elsets : {len(mesh.elsets)}")

    refiner = Refiner(mesh)
    refined = refiner.refine()
    n_hex2 = sum(len(es) for _, es in refined.hex_blocks)
    n_quad2 = sum(len(es) for _, es in refined.quad_blocks)
    print(f"output: {args.output}")
    print(f"  nodes : {len(refined.nodes)}")
    print(f"  hex   : {n_hex2}")
    print(f"  quad  : {n_quad2}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_inp(refined, args.output)
    if n_hex2 != n_hex * 8 or n_quad2 != n_quad * 4:
        print("WARNING: child counts do not match expected x8/x4 multipliers", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
