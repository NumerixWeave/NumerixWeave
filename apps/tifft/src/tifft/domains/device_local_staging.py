"""Fail-closed staging of host laminate geometry for a two-law device batch."""

import numpy as np


def stage_device_local_geometry(local_problems, dims, *, yarn_law, matrix_law):
    """Return device fractions, areas, normals, and accepted interface damage.

    A host pure boxel always has ``f_y=1``; on the device a pure matrix boxel
    gets fraction 0, so coincident stiffnesses (ambiguous identity) are rejected.
    """
    shape = tuple(int(n) for n in dims)
    if len(shape) != 3 or any(n < 1 for n in shape):
        raise ValueError("device local geometry requires a nonempty 3D lattice")
    problems = tuple(local_problems)
    if len(problems) != int(np.prod(shape)):
        raise ValueError("device local problem count disagrees with lattice")
    if np.array_equal(yarn_law.C_mandel, matrix_law.C_mandel):
        raise ValueError("device constituent identity is ambiguous: stiffnesses coincide")

    def same_law(left, right):
        return (
            np.array_equal(left.C_mandel, right.C_mandel)
            and left.degradation == right.degradation
            and left.split == right.split
        )

    fractions = np.empty(len(problems), dtype=np.float64)
    area = np.empty(len(problems), dtype=np.float64)
    normals = np.empty((len(problems), 3), dtype=np.float64)
    accepted_z = np.empty(len(problems), dtype=np.float64)
    for ordinal, problem in enumerate(problems):
        if problem.dimension == 0:
            if not same_law(problem.yarn_law, problem.matrix_law):
                raise ValueError("pure host boxel has nonidentical constituent laws")
            is_yarn = same_law(problem.yarn_law, yarn_law)
            is_matrix = same_law(problem.yarn_law, matrix_law)
            if is_yarn == is_matrix:
                raise ValueError("pure host constituent has ambiguous device identity")
            fractions[ordinal] = 1.0 if is_yarn else 0.0
        else:
            if not same_law(problem.yarn_law, yarn_law) or not same_law(
                problem.matrix_law, matrix_law
            ):
                raise ValueError("mixed host boxel differs from device constituent pair")
            fractions[ordinal] = problem.f_y
        area[ordinal] = problem.a_gamma
        normals[ordinal] = problem.n
        accepted_z[ordinal] = problem.z_n
    return (
        fractions.reshape(shape),
        area.reshape(shape),
        normals.reshape((*shape, 3)),
        accepted_z.reshape(shape),
    )


def stage_variable_constituent_geometry(local_problems, dims):
    """Stage per-boxel host-law stiffness; degradation and interface laws must be shared."""
    shape = tuple(int(n) for n in dims)
    problems = tuple(local_problems)
    if len(shape) != 3 or len(problems) != int(np.prod(shape)):
        raise ValueError("local population does not match the three-dimensional grid")
    reference = problems[0].yarn_law
    reference_interface = next((p.interface_params for p in problems if p.dimension == 6), None)
    fractions = np.empty(len(problems), dtype=np.float64)
    area = np.empty(len(problems), dtype=np.float64)
    normals = np.empty((len(problems), 3), dtype=np.float64)
    accepted_z = np.empty(len(problems), dtype=np.float64)
    cy = np.empty((len(problems), 6, 6), dtype=np.float64)
    cm = np.empty((len(problems), 6, 6), dtype=np.float64)
    for ordinal, problem in enumerate(problems):
        for law in (problem.yarn_law, problem.matrix_law):
            if law.degradation != reference.degradation or law.split != reference.split:
                raise ValueError("variable constituent batch requires one degradation law")
        if problem.dimension == 6 and problem.interface_params != reference_interface:
            raise ValueError("variable constituent batch requires one interface law")
        if problem.dimension == 0 and not np.array_equal(
            problem.yarn_law.C_mandel, problem.matrix_law.C_mandel
        ):
            raise ValueError("pure boxel carries different constituent stiffnesses")
        fractions[ordinal] = problem.f_y
        area[ordinal] = problem.a_gamma
        normals[ordinal] = problem.n
        accepted_z[ordinal] = problem.z_n
        cy[ordinal] = problem.yarn_law.C_mandel
        cm[ordinal] = problem.matrix_law.C_mandel
    return (
        fractions.reshape(shape),
        area.reshape(shape),
        normals.reshape((*shape, 3)),
        accepted_z.reshape(shape),
        (cy.reshape((*shape, 6, 6)), cm.reshape((*shape, 6, 6))),
        reference,
        reference_interface,
    )
