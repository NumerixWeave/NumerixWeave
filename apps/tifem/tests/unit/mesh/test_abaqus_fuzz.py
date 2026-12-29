"""Random small Abaqus files in random formatting read back as the mesh they were made from.

Each seed first makes the data of a mesh: nodes, element blocks of random types, and node and
element sets with the members they end with. A set is sorted (each member once) or UNSORTED
(repeats and all); it may hold an earlier set whole; its name is in quotes, where two names
may differ only in case, or without, then written in any case and with blanks. The expected
mesh is built from that data alone. Only then is the data written as an input file in random
formatting: keyword and parameter case, spaces around commas and ``=``, keyword lines continued
after a comma, elements over several lines, left-out zero coordinates, Fortran exponents,
comments and blank lines anywhere, CRLF line ends, a UTF-8 byte-order mark, parts of the file
moved into nested include files, a set written over several definitions (numbers, GENERATE
lines that end on their last number, names of earlier sets, members given again), sets on
``*NODE`` and ``*ELEMENT`` lines, and the layout of Abaqus/CAE: one part and one instance, or an
instance meshed on its own, with a reference point and its sets in the assembly. The reader,
with a random chunk size, must give exactly the expected mesh, or refuse a file with an UNSORTED
element set that goes back to an earlier element block, which the mesh cannot hold.
"""

from __future__ import annotations

import meshio
import numpy as np
import pytest
from _helpers.abaqus_files import mesh_differences

from tifem.Mesh import abaqus

TYPES = {
    "C3D8R": ("hexahedron", 8), "C3D20": ("hexahedron20", 20), "C3D4": ("tetra", 4),
    "C3D10": ("tetra10", 10), "C3D6": ("wedge", 6), "S4R": ("quad", 4), "S3": ("triangle", 3),
    "STRI65": ("triangle6", 6), "S8R": ("quad8", 8), "T3D2": ("line", 2), "B33": ("line", 2),
}  # fmt: skip


def _labels(rng, n):
    """``n`` distinct positive numbers in runs of consecutive ones with gaps between."""
    out, nxt = [], int(rng.integers(1, 20))
    while len(out) < n:
        run = int(rng.integers(1, 9))
        out += list(range(nxt, nxt + run))
        nxt += run + int(rng.integers(1, 6))
    return out[:n]


class _Set:
    """A set as data: the members it ends with and the definitions that will write them."""

    def __init__(self, kind, scope, name, quoted):
        self.kind, self.scope = kind, scope
        self.name = name  # as the mesh keeps it: the spelling of the first definition
        self.quoted = quoted
        self.unsorted = False
        self.members: list[int] = []
        # one *NSET or *ELSET each: {"tokens": [...], "generate": bool, "instance": bool},
        # or {"reference_point": True} for a line of the node of the assembly
        self.pieces: list[dict] = []
        self.reference_point = False
        self.written = False


class _Model:
    """The data of one mesh, made before any line is written."""

    def __init__(self, rng):
        self.rng = rng
        self.layout = ["flat", "part", "instance"][int(rng.choice(3, p=[0.5, 0.3, 0.2]))]
        n_nodes = int(rng.integers(20, 60))
        self.node_labels = _labels(rng, n_nodes)
        coords = rng.random((n_nodes, 3)) * 10 - 5
        coords[rng.random((n_nodes, 3)) < 0.2] = 0.0
        order = rng.permutation(n_nodes)
        self.written = [self.node_labels[k] for k in order]  # nodes in the order of the file
        self.points = coords[order]
        self.blocks = []  # (abaqus type, cell, element labels, node labels of each element)
        element_labels = _labels(rng, 200)
        rng.shuffle(element_labels)
        used = 0
        for _ in range(int(rng.integers(1, 5))):
            abaqus_type = list(TYPES)[int(rng.integers(len(TYPES)))]
            cell, size = TYPES[abaqus_type]
            labels = element_labels[used : used + int(rng.integers(1, 8))]
            used += len(labels)
            rows = [rng.choice(self.node_labels, size, replace=False).tolist() for _ in labels]
            self.blocks.append((abaqus_type, cell, labels, rows))
        self.element_labels = element_labels[:used]
        self.reference_label = int(rng.choice([1, self.written[0], 7777]))
        self.sets: list[_Set] = []  # sets of *NSET and *ELSET, in the order of definition
        self.inline: list[_Set] = []  # sets named on *NODE and *ELEMENT lines only
        self.node_inline: dict[int, tuple[_Set, int]] = {}  # first node row -> (set, end)
        self.element_inline: dict[int, _Set] = {}  # block -> its set
        self.count = 0
        self.make_inline_sets()
        for scope in ["model"] if self.layout == "flat" else ["part", "assembly"]:
            for _ in range(int(rng.integers(1, 7))):
                kind = "node" if rng.random() < 0.5 else "element"
                s = self.make_set(kind, scope)
                # mostly an UNSORTED element set in the order of the blocks, which the mesh can
                # hold; now and then one that goes back, which the reader refuses
                for _ in range(5):
                    if not self.goes_back(s) or rng.random() < 0.1:
                        break
                    s = self.make_set(kind, scope)
                self.sets.append(s)

    def goes_back(self, s):
        """Whether ``s`` is an UNSORTED element set that takes an element of an earlier block
        after one of a later block."""
        if s.kind != "element" or not s.unsorted:
            return False
        block = {label: b for b, (_, _, labels, _) in enumerate(self.blocks) for label in labels}
        return any(block[a] > block[b] for a, b in zip(s.members, s.members[1:], strict=False))

    def new_set(self, kind, scope):
        """A set with a new name: in quotes, possibly the twin in case of the last name in
        quotes, or without quotes in a random case and maybe with a blank inside."""
        self.count += 1
        rng = self.rng
        if rng.random() < 0.3:
            quoted = [s for s in [*self.sets, *self.inline] if s.quoted]
            names = {s.name for s in [*self.sets, *self.inline]}
            if quoted and rng.random() < 0.5 and quoted[-1].name.swapcase() not in names:
                return _Set(kind, scope, quoted[-1].name.swapcase(), True)
            return _Set(kind, scope, f"Q{kind[0]} set {self.count}", True)
        name = "".join(c.swapcase() if rng.random() < 0.4 else c for c in f"{kind}_{self.count}")
        if rng.random() < 0.3:
            k = int(rng.integers(1, len(name)))
            name = name[:k] + " " + name[k:]
        return _Set(kind, scope, name, False)

    def make_inline_sets(self):
        rng, scope = self.rng, "model" if self.layout == "flat" else "part"
        start = 0
        while start < len(self.written):
            stop = start + int(rng.integers(1, len(self.written) - start + 1))
            if rng.random() < 0.2:
                s = self.new_set("node", scope)
                s.members = self.written[start:stop]
                self.inline.append(s)
                self.node_inline[start] = (s, stop)
            start = stop
        for b, (_, _, labels, _) in enumerate(self.blocks):
            if rng.random() < 0.4:
                earlier = [s for s in self.inline if s.kind == "element"]
                if earlier and rng.random() < 0.3:  # one name on two *ELEMENT lines
                    s = earlier[-1]
                else:
                    s = self.new_set("element", scope)
                    self.inline.append(s)
                s.members += labels
                self.element_inline[b] = s

    def make_set(self, kind, scope):
        rng = self.rng
        s = self.new_set(kind, scope)
        s.unsorted = rng.random() < 0.3
        labels = self.node_labels if kind == "node" else self.element_labels
        known = set(labels)
        if scope == "assembly" and kind == "node" and rng.random() < 0.3:
            s.reference_point = True  # a line of the node of the assembly, which is left out
            s.pieces.append({"reference_point": True})
        for _ in range(int(rng.integers(1, 4))):
            before = len(s.members)  # the members of s before this definition
            # in the assembly, a definition of INSTANCE= takes numbers and sets of the instance
            instance = scope == "assembly" and rng.random() < 0.5
            if rng.random() < 0.3:
                tokens = []
                for _ in range(int(rng.integers(1, 4))):
                    step = int(rng.integers(1, 4))
                    run = [labels[int(rng.integers(len(labels)))]]
                    while run[-1] + step in known and len(run) < 5 and rng.random() < 0.8:
                        run.append(run[-1] + step)
                    if s.unsorted or not set(run) & set(s.members):
                        s.members += run
                        tokens.append((run[0], run[-1], step))
                if tokens:
                    s.pieces.append({"tokens": tokens, "generate": True, "instance": True})
                continue
            tokens = []
            if before and not instance and rng.random() < 0.2:
                tokens.append(("set", s))  # the set itself, as it is before this line
                if s.unsorted:
                    s.members += s.members[:before]
            earlier = [
                t for t in [*self.sets, *self.inline]
                if t.kind == kind and not (instance and t.scope == "assembly")
                and (scope == "assembly" or t.scope != "assembly")
            ]  # fmt: skip
            for _ in range(int(rng.integers(1, 9))):
                pick = rng.random()
                if pick < 0.2 and earlier:
                    t = earlier[int(rng.integers(len(earlier)))]
                    plain = len(set(t.members)) == len(t.members)
                    if s.unsorted or (plain and not set(t.members) & set(s.members)):
                        tokens.append(("set", t))
                        s.members += t.members
                elif pick < 0.3 and s.members and not s.unsorted:
                    # a member given again: a sorted set holds it once
                    tokens.append(("number", s.members[int(rng.integers(len(s.members)))]))
                else:
                    label = labels[int(rng.integers(len(labels)))]
                    if s.unsorted or label not in s.members:
                        tokens.append(("number", label))
                        s.members.append(label)
            if tokens:
                s.pieces.append({"tokens": tokens, "generate": False, "instance": instance})
        return s

    def expected(self):
        """The mesh the data describes. Sets of *NSET and *ELSET come in the order of their
        definitions, then those named on *NODE and *ELEMENT lines only (meshio's order); a
        set of the reference point alone is not in the mesh."""
        row = {label: k for k, label in enumerate(self.written)}
        cells = [
            (c, np.array([[row[a] for a in r] for r in rows])) for _, c, _, rows in self.blocks
        ]
        place = {
            label: (b, k)
            for b, (_, _, labels, _) in enumerate(self.blocks)
            for k, label in enumerate(labels)
        }
        point_sets, cell_sets = {}, {}
        for s in [*self.sets, *self.inline]:
            if s.kind == "node" and not (s.reference_point and not s.members):
                point_sets[s.name] = np.array([row[m] for m in s.members], dtype=np.int32)
            elif s.kind == "element":
                cell_sets[s.name] = [
                    np.array([place[m][1] for m in s.members if place[m][0] == b], dtype=np.int32)
                    for b in range(len(self.blocks))
                ]
        return meshio.Mesh(self.points, cells, point_sets=point_sets, cell_sets=cell_sets)


class _Writer:
    """The input file of a model, as lines in units that stay together."""

    def __init__(self, rng, model):
        self.rng = rng
        self.model = model
        self.units: list[list[str]] = []
        self.instance = '"Body 1"' if rng.random() < 0.3 else "Body-1"

    def case(self, word):
        pick = self.rng.integers(3)
        return word.upper() if pick == 0 else word.lower() if pick == 1 else word.title()

    def comma(self):
        return [",", ", ", " ,", " , ", ",\t"][int(self.rng.integers(5))]

    def noise(self):
        if self.rng.random() < 0.15:
            self.units.append(
                [["** a comment, with commas", "", "   ", "**"][int(self.rng.integers(4))]]
            )

    def keyword(self, name, params=()):
        self.noise()
        params = list(params)
        if len(params) > 2 and self.rng.random() < 0.3:
            rest = params[1:]
            self.rng.shuffle(rest)
            params = [params[0], *rest]
        words = ["*" + self.case(name)]
        for key, value in params:
            key = self.case(key)
            words.append(
                key
                if value is None
                else f"{key}{[' = ', '=', '= '][int(self.rng.integers(3))]}{value}"
            )
        unit, line = [], words[0]
        for word in words[1:]:
            if self.rng.random() < 0.25:  # continue the keyword line on the next line
                unit.append(line + ",")
                if self.rng.random() < 0.3:
                    unit.append("** between a keyword line and its end")
                line = "  " + word
            else:
                line += self.comma() + word
        unit.append(line)
        self.units.append(unit)

    def data(self, values, trailing_ok=True):
        self.noise()
        line = self.comma().join(map(str, values))
        if trailing_ok and self.rng.random() < 0.2:
            line += ","
        self.units.append([line])

    def number(self, v):
        pick = self.rng.random()
        if pick < 0.3:
            return repr(float(v))
        if pick < 0.5:  # a Fortran exponent
            return f"{v:.17e}".replace("e", "D" if self.rng.random() < 0.5 else "d")
        return f"{v:.17g}"

    def spelling(self, s, first=False):
        """The name of ``s`` as written: as kept, at its first definition; later, when it has
        no quotes, in any case and with blanks moved, or in quotes in upper case without
        blanks, which Abaqus takes for the same name."""
        if s.quoted:
            return f'"{s.name}"'
        if first:
            return s.name
        key = s.name.replace(" ", "").upper()
        if self.rng.random() < 0.15:
            return f'"{key}"'
        name = "".join(c.swapcase() if self.rng.random() < 0.5 else c for c in key)
        if self.rng.random() < 0.3:
            k = int(self.rng.integers(1, len(name)))
            name = name[:k] + "  " + name[k:]
        return name

    def mesh(self):
        m, rng = self.model, self.rng
        start = 0
        while start < len(m.written):
            params = []
            if start in m.node_inline:
                s, stop = m.node_inline[start]
                params.append(("NSET", self.spelling(s, first=True)))
            else:
                limit = min([b for b in m.node_inline if b > start], default=len(m.written))
                stop = start + int(rng.integers(1, limit - start + 1))
            self.keyword("node", params)
            for label, xyz in zip(m.written[start:stop], m.points[start:stop], strict=True):
                values = [label, *(self.number(v) for v in xyz)]
                while len(values) > 1 and xyz[len(values) - 2] == 0 and rng.random() < 0.7:
                    values.pop()
                self.data(values)
            start = stop
        named = set()
        for b, (abaqus_type, _, labels, rows) in enumerate(m.blocks):
            params = [("TYPE", abaqus_type)]
            if b in m.element_inline:
                s = m.element_inline[b]
                params.append(("ELSET", self.spelling(s, first=id(s) not in named)))
                named.add(id(s))
            self.keyword("element", params)
            for label, row in zip(labels, rows, strict=True):
                values = [label, *row]
                cuts = sorted(rng.choice(np.arange(1, len(values)), size=min(int(rng.integers(0, 3)), len(values) - 1), replace=False).tolist())  # fmt: skip
                self.noise()
                unit, at = [], 0
                for cut in [*cuts, len(values)]:
                    end = "," if cut < len(values) and rng.random() < 0.7 else ""
                    unit.append(self.comma().join(map(str, values[at:cut])) + end)
                    at = cut
                self.units.append(unit)
            if rng.random() < 0.3:  # the next node set between element blocks
                waiting = [s for s in m.sets if s.scope != "assembly" and not s.written]
                if waiting and waiting[0].kind == "node":
                    self.sets(waiting[:1])

    def sets(self, sets):
        for s in sets:
            if not s.written:
                s.written = True
                for k, piece in enumerate(s.pieces):
                    self.piece(s, piece, first=k == 0)

    def piece(self, s, piece, first):
        kind = "NSET" if s.kind == "node" else "ELSET"
        params = [(kind, self.spelling(s, first))]
        if s.unsorted:
            params.append(("UNSORTED", None))
        if self.rng.random() < 0.2:
            params.append(("INTERNAL", None))
        if piece.get("reference_point"):
            self.keyword(kind.lower(), params)
            self.data([self.model.reference_label])
            return
        assembly = s.scope == "assembly"
        if assembly and piece["instance"]:
            params.append(("INSTANCE", self.instance))
        if piece["generate"]:
            self.keyword(kind.lower(), [*params, ("GENERATE", None)])
            for first_label, last, step in piece["tokens"]:
                written_step = [step] if step > 1 or self.rng.random() < 0.5 else []
                self.data([first_label, last, *written_step], False)
            return
        self.keyword(kind.lower(), params)
        texts = []
        for what, value in piece["tokens"]:
            if what == "number":
                # in the assembly without INSTANCE=, a number of the instance is qualified
                qualified = assembly and not piece["instance"]
                texts.append(f"{self.instance}.{value}" if qualified else str(value))
            else:
                text = self.spelling(value)
                # a set of the instance named from the assembly: <instance>.<name>, which a
                # line of INSTANCE= may leave out
                if assembly and value.scope == "part":
                    if not piece["instance"] or self.rng.random() < 0.5:
                        text = f"{self.instance}.{text}"
                texts.append(text)
        while texts:
            take = int(self.rng.integers(1, 6))
            self.data(texts[:take])
            texts = texts[take:]


def _write(rng, model, folder):
    w = _Writer(rng, model)
    if rng.random() < 0.5:
        w.keyword("heading")
        w.units.append(["a title line, with a comma"])
    of_the_mesh = [s for s in model.sets if s.scope != "assembly"]
    if model.layout == "flat":
        w.mesh()
        w.sets(of_the_mesh)
    else:
        w.keyword("part", [("NAME", "Body")])
        if model.layout == "part":
            w.mesh()
            w.sets(of_the_mesh)
        w.keyword("end part")
        w.keyword("assembly", [("NAME", "Assembly")])
        w.keyword("instance", [("NAME", w.instance), ("PART", "body")])
        if rng.random() < 0.3:
            w.data(["0.", "0.", "0."], False)
        if model.layout == "instance":  # meshed on its own: the part is empty
            w.mesh()
            w.sets(of_the_mesh)
        w.keyword("end instance")
        # a reference point: a node of the assembly, numbered on its own, and its set
        w.keyword("node")
        w.data([model.reference_label, "1.", "2.", "3."])
        w.keyword("nset", [("NSET", "RP-1"), ("INTERNAL", None)])
        w.data([model.reference_label])
        w.sets([s for s in model.sets if s.scope == "assembly"])
        w.keyword("end assembly")
    if rng.random() < 0.5:
        w.keyword("material", [("NAME", "steel")])
        w.keyword("elastic")
        w.units.append(["210000., 0.3"])
    return _with_includes(rng, w.units, folder)


def _with_includes(rng, units, folder, depth=0, name="mesh.inp"):
    """Write ``units`` to ``folder / name``, some runs of units moved into include files in a
    folder below, which may move runs of theirs again. A file may have CRLF line ends and a
    UTF-8 byte-order mark."""
    lines = []
    k = 0
    while k < len(units):
        if depth < 2 and len(units) - k > 2 and rng.random() < 0.06:
            run = int(rng.integers(1, min(12, len(units) - k) + 1))
            below = folder / f"inc{depth}_{k}"
            below.mkdir()
            _with_includes(rng, units[k : k + run], below, depth + 1, "part.inp")
            lines.append(
                f"*{['INCLUDE', 'include', 'Include'][int(rng.integers(3))]}, INPUT={below.name}/part.inp"
            )
            k += run
        else:
            lines += units[k]
            k += 1
    end = "\r\n" if rng.random() < 0.3 else "\n"
    path = folder / name
    bom = b"\xef\xbb\xbf" if rng.random() < 0.2 else b""
    path.write_bytes(bom + (end.join(lines) + end).encode())
    return path


@pytest.mark.parametrize("seed", range(300))
def test_a_random_file_reads_back_as_the_mesh_it_was_made_from(tmp_path, monkeypatch, seed):
    rng = np.random.default_rng(seed)
    model = _Model(rng)
    expected = model.expected()
    path = _write(rng, model, tmp_path)
    monkeypatch.setattr(abaqus, "CHUNK_LINES", int(rng.choice([1, 2, 5, 64, 65536])))
    back = [s for s in model.sets if model.goes_back(s)]
    if back:
        with pytest.raises(abaqus.AbaqusInputError, match="cannot keep this order") as error:
            abaqus.read_abaqus(path)
        assert any(f"set {s.name!r} is UNSORTED" in str(error.value) for s in back)
        return
    assert mesh_differences(abaqus.read_abaqus(path), expected) == []
