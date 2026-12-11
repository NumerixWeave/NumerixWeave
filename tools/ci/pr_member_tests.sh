#!/usr/bin/env bash
# The fast PR test selection for one workspace member. Single source for every
# leg of the member matrix in .github/workflows/ci.yml (Linux and macOS), so all
# legs run exactly the same tests.
#
#   bash tools/ci/pr_member_tests.sh <member>     e.g. apps/tipf
#
# Run from the repository root. see lessons L201, L202, and L203
set -euo pipefail

MEMBER="${1:?usage: bash tools/ci/pr_member_tests.sh <member>}"

if [[ "$MEMBER" == "libs/nw-flowtrace" ]]; then
  uv run --group docs pytest "$MEMBER/tests" -q
elif [[ "$MEMBER" == "apps/tipf" ]]; then
  # tipf is fully tier-migrated (apps/tipf/tests/conftest.py applies the
  # tier marker from the directory name), so the PR gate runs the
  # unit + integration + regression tiers in one invocation. e2e and
  # anything slow/gpu-marked stay on the workflow_dispatch full suite.
  # This branch must precede the generic tests/unit branch below,
  # which would otherwise match tipf and select only tests/unit.
  uv run --group docs pytest \
    apps/tipf/tests/unit \
    apps/tipf/tests/integration \
    apps/tipf/tests/regression -q \
    -m "not slow and not gpu and not gui and not requires_display and not requires_gmsh and not requires_pyvista and not requires_meshio"
elif [[ "$MEMBER" == "libs/tidist" ]]; then
  # tidist's multi-rank behaviour is only exercised by its integration tier (spawned ranks
  # over the loopback transport), so the PR gate runs the whole suite. It is small; the
  # mpi-marked tests skip without mpiexec. Must precede the generic tests/unit branch.
  uv run --group docs pytest libs/tidist/tests -q -m "not slow and not gpu and not mpi"
elif find "$MEMBER/tests/unit" -type f -name 'test_*.py' \
    ! -path '*/gui/*' -print -quit 2>/dev/null | grep -q .; then
  uv run --group docs pytest "$MEMBER/tests/unit" -q \
    -m "not gpu and not gui and not requires_display and not requires_gmsh and not requires_pyvista and not requires_meshio"
elif [[ "$MEMBER" == "apps/tifem" ]]; then
  test -f apps/tifem/src/tifem/__init__.py
  test ! -d apps/tifem/src/tifem/Solvers
  test ! -d apps/tifem/src/tifem/Constit
else
  uv run --group docs pytest "$MEMBER/tests" -q \
    -m "unit and not gpu and not gui and not requires_display and not requires_gmsh and not requires_pyvista and not requires_meshio"
fi
