"""Elements from installed ``element/1`` packages, chosen by ``mesh.table_element``.

An element is chosen by the name of its entry point in ``numerixweave.elements``; a
configuration never names a file. The table is found, hash-checked and checked statically by
``ticonstit.user_law.packages.installed_element``. A table element runs only with
``type: Law`` cards, the one route that has an element loop over any table.

Two cells run. The 8-node hexahedron on ``element_type: hex8`` meshes: the hexahedron readers
and the output keep the node order of the files, which is VTK's, so its table must list its
nodes in that order. The 6-node wedge on ``element_type: wedge6`` meshes, a type that exists
only as a table: the reader puts its cells in the table's node order, whatever order the
table chooses (``tifem.Mesh.table_cells``). Pressure loads act on its triangle and
quadrilateral faces; the other features that read the faces or the cells of a hexahedron are
refused with it (:func:`wedge_problems`).

:func:`table_element_problems` lists every reason a configuration cannot use its table
element; nothing here needs Taichi.
"""

from __future__ import annotations

from typing import Any

#: Cells a table element can run on, with the ``mesh.element_type`` whose files hold them.
RUNNABLE_CELLS = {("hex", 8): "hex8", ("wedge", 6): "wedge6"}

#: Element types that exist only as tables: they need ``mesh.table_element``.
TABLE_ONLY_TYPES = frozenset({"wedge6"})

#: Element types whose files the hexahedron readers deliver in VTK node order, unchanged.
_VTK_ORDER_TYPES = frozenset({"hex8"})


def is_element_name(name: str) -> bool:
    """Whether ``name`` can be the name of an installed element: an identifier."""
    return isinstance(name, str) and name.isidentifier()


def resolve_table_element(name: str) -> Any:
    """The checked ``ElementTable`` of the installed element ``name``.

    Raises ``ValueError`` naming the installed elements when there is no such element, and
    ``ticonstit.user_law.UserLawError`` with every problem when its package refuses it.
    """
    from ticonstit.user_law.packages import installed_element, installed_element_names

    table = installed_element(name)
    if table is None:
        raise ValueError(
            f"mesh.table_element={name!r} is not an installed element; installed: "
            f"{installed_element_names()}"
        )
    return table


def runnable_problems(table: Any, element_type: str) -> list[str]:
    """Why ``table`` cannot run on a mesh of ``element_type``; empty when it can."""
    key = (table.cell, table.n_nodes)
    needed = RUNNABLE_CELLS.get(key)
    where = f"mesh.table_element={table.name!r}"
    if needed is None:
        cells = ", ".join(f"{n}-node {c}" for c, n in RUNNABLE_CELLS)
        return [
            f"{where} is a {table.n_nodes}-node {table.cell}; a table element runs on "
            f"{cells} only: the mesh readers know no other cell for it"
        ]
    problems = []
    if needed in _VTK_ORDER_TYPES and tuple(table.vtk[1]) != tuple(range(table.n_nodes)):
        problems.append(
            f"{where} lists its nodes in another order than VTK (vtk.permutation "
            f"{list(table.vtk[1])}); the mesh files give the element its nodes in VTK order"
        )
    if element_type != needed:
        problems.append(
            f"mesh.element_type must be {needed!r} for the {table.n_nodes}-node {table.cell} "
            f"table {table.name!r} (got {element_type!r})"
        )
    return problems


def table_element_problems(config: Any) -> list[str]:
    """Every problem of ``mesh.table_element`` in ``config``; empty when it is unset or valid."""
    from ticonstit.user_law import UserLawError
    from tifem.Sim_managers.config.predicates import is_user_law_card

    name = getattr(config.mesh, "table_element", None)
    if name is None:
        return []
    problems = []
    others = [card.id for card in config.materials if not is_user_law_card(card)]
    if others:
        problems.append(
            f"mesh.table_element={name!r} runs with type: Law cards only; materials ids "
            f"{others} are not Law cards (the other integrators have no loop over a table)"
        )
    try:
        table = resolve_table_element(name)
    except UserLawError as exc:
        return problems + [f"mesh.table_element: {exc.subject}: {e}" for e in exc.errors]
    except ValueError as exc:
        return [*problems, str(exc)]
    problems += runnable_problems(table, config.mesh.element_type)
    if table.cell == "wedge":
        problems += wedge_problems(config)
    return problems


def wedge_problems(config: Any) -> list[str]:
    """What a run on the 6-node wedge cannot do yet, each by its path.

    Heat fluxes and radiation read hexahedron faces; a pressure load acts on the wedge's
    triangles and quadrilaterals (``tifem.bc_loads.face_pressure``). Those two are refused,
    with a mesh file whose wedge node order is not established. Contact, cohesive faces,
    erosion, phase field, heating, decomposed runs and other material types are refused for
    every Law card (``SimConfig._validate_user_law_scope``) and for every table element
    (:func:`table_element_problems`).
    """
    from tifem.Mesh.table_cells import file_format_problem

    problems = []
    name = config.mesh.table_element
    where = f"with the wedge of mesh.table_element={name!r}"
    for i, load in enumerate(config.boundary_conditions.loads):
        if load.type in ("heat_flux", "radiation"):
            problems.append(
                f"boundary_conditions.loads[{i}]: a {load.type} load on {load.region!r} is "
                f"refused {where}: it is applied on hexahedron faces; of the face loads only "
                "pressure acts on the wedge's triangles and quadrilaterals"
            )
    problem = file_format_problem(config.mesh.file, "wedge")
    if problem:
        problems.append(problem)
    return problems
