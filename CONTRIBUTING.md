# Contributing to NumerixWeave

Thank you for your interest. NumerixWeave is a family of Taichi-based tools for
computational mechanics. This page explains how to set up a checkout, how to
check a change, and how a contribution travels from your pull request to a
release.

Questions about using the packages belong in
[GitHub Discussions](https://github.com/NumerixWeave/NumerixWeave/discussions). Bug
reports and feature requests belong in
[GitHub Issues](https://github.com/NumerixWeave/NumerixWeave/issues). Everyone taking
part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## How a contribution travels

Please read this before you spend time on a pull request, so that nothing about
it is a surprise.

Development happens in a private repository. Each release arrives in this
repository as a single commit, so the history here is one commit per release.
Pull requests from outside therefore work like this:

1. Open your pull request against the `dev` branch of this repository. `main`
   is the release branch and does not take pull requests.
2. It is reviewed here, in public. Review comments and CI results appear on the
   pull request as usual.
3. When it is accepted, the maintainers apply it in the private repository with
   your authorship preserved (you stay the author of the commit).
4. It appears in the next release. Your pull request is then **closed, not
   merged**, with a comment that points to the release that contains it.

A closed pull request is the normal outcome of an accepted contribution. It does
not mean the change was rejected.

Before a contribution can be accepted, you sign the
[Contributor License Agreement](CLA.md) once. On your first pull request the
CLA Assistant bot posts a link; you sign in with your GitHub account and accept
the agreement, and that covers your later pull requests too. You keep the
copyright in your work. The agreement lets the Maintainer it names distribute
your work under the project's licence, the GNU Lesser General Public License,
version 3 only (LGPL-3.0-only), and also under other terms, for example a
commercial licence alongside the LGPL. If your employer may own what you write,
make sure you are allowed to sign.

For anything larger than a small fix, open an issue or a discussion first so
that the maintainers can say whether it fits.

## Set up a checkout

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). NW_Engine, the Taichi backend, has wheels
only for CPython 3.12 on Linux x86_64, Linux aarch64 and macOS arm64.

```bash
git clone https://github.com/NumerixWeave/NumerixWeave.git
cd NumerixWeave
git checkout dev
uv sync --all-packages
```

This creates `.venv` and installs every workspace member and the `dev` group,
which includes gmsh. gmsh is needed to generate the FEM demo meshes and by the
tests that read them. Run `uv sync --all-packages` again after any change to a
`pyproject.toml`.

Taichi has no wheel for some platforms (for example aarch64 Linux), and `uv sync`
fails there during resolution. That is a Taichi limitation. Backend and
precision support is described in
[`docs/backend_support.md`](docs/backend_support.md).

## Run the tests

Run **one pytest invocation per workspace member**:

```bash
uv run pytest libs/ticonstit/tests -q
uv run pytest libs/tisolvers/tests -q
uv run pytest libs/tiprpo/tests -q
uv run pytest apps/tifem/tests -q
uv run pytest apps/tifft/tests -q
uv run pytest apps/tipf/tests -q
uv run pytest tools/tests -q
```

Do not combine members in one command. Several members have a test-support
package of the same name (`_helpers`) that their tests import by that name, and
each member's `conftest.py` sets up its own import path and Taichi session, so
a single run that spans members can import another member's helpers or fail at
collection.

While you work, run only the tests that cover your change. Some Taichi test
files compile many kernels and take a long time on a cold cache; high CPU use
in a first run is usually compilation, not a hang.

CI is CPU-only. CUDA is validated offline by the maintainers, so a change that
touches a GPU path is checked on CUDA before it is released, even when CI is
green. Tests that need gmsh skip when it is missing; set `NW_REQUIRE_GMSH=1` to
make them fail instead.

### Where tests go

Each member owns its tests under `<member>/tests/`, filed by purpose:
`unit/`, `integration/`, `regression/` (named after the issue, for example
`test_issue440_*.py`) and `e2e/`. A directory decides the tier marker, so you do
not add it by hand. Tests that span several packages go in `tests/cross_package/`.
The taxonomy, naming rules and CI selection are in
[`docs/testing_strategy.md`](docs/testing_strategy.md). A bug fix comes with a
regression test that fails without the fix.

### Numerical conventions for tests

- Compare `ti.f64` results against a reference with `rtol=1e-10`.
- Use `rtol=1e-5` for `ti.f32` paths and for paths with non-deterministic
  reductions (atomics). MINRES and GMRES stall near a true relative residual of
  2e-5 in f32, so solve them to `rtol=1e-4` there.
- Say the frame and the units of a physical quantity in its variable name or
  docstring. Do not rely on silent assumptions.
- Prefer an independent reference (an analytic solution or a separate
  implementation) to a stored output of the code under test.

## Lint and format

```bash
uvx ruff@0.15.10 format .
uvx ruff@0.15.10 check .
```

Use exactly this ruff version; other versions format and lint differently.
Python style follows the settings in the root `pyproject.toml`.

## Dependency rules

The workspace is a directed acyclic graph, and a few rules protect it. The full
list, with the way each one is enforced, is in [`INVARIANTS.md`](INVARIANTS.md).
In plain words:

- **Libraries are leaves.** Packages under `libs/` do not import or depend on
  any other NumerixWeave package. For example `tisolvers` never imports
  `ticonstit`; a solver that needs material behaviour receives it as a callable
  or object from the caller.
- **Applications never import applications.** `tifem`, `tifft` and `tipf` may
  use any library but not each other. Code that two applications need moves into
  a library.
- **Applications consume solvers and constitutive laws from the libraries.** An
  application owns the assembly (operators, fields, boundary conditions, loading,
  output) and calls `tisolvers` for iterative solves and `ticonstit` for
  constitutive laws. It does not carry its own CG, Newton or return-map code. If
  a library lacks something, add it to the library.

Check the graph before you push:

```bash
python tools/check_dependency_graph.py   # exit 0 clean, 1 violation, 2 parse error
```

Layout, `pyproject.toml` shape and the experimental-feature rules are in
[`INVARIANTS.md`](INVARIANTS.md) and [`MONOREPO_LAYOUT.md`](MONOREPO_LAYOUT.md).

## Documentation

Documentation lives under `docs/`, sectioned per package
(`docs/libs/<pkg>/`, `docs/apps/<pkg>/`); a member's own `docs/` folder holds
maintainer notes that are not part of the site. Examples
live under `examples/`, organised by workflow (`examples/fem/`, `examples/fft/`,
`examples/pf/`). Documentation changes go in the same pull request as the code
they describe. Build the site with:

```bash
uv sync --all-packages --group docs
uv run --group docs mkdocs build -f mkdocs.yml --strict
```

Do not add generated simulation output (VTK, NPZ and similar) to a pull request.

## Experimental features

Some options are marked experimental. They can be selected from a config, but
they have no independent reference test and are outside the release gate, so
they may change or be removed in any minor release without a deprecation
period. A config that uses one must set `allow_experimental: true` at the top
level, and a run that uses one warns once and records it in its output
metadata. The rules are `INV-EXP-1` to `INV-EXP-7` in
[`INVARIANTS.md`](INVARIANTS.md). If you add an option whose results are not yet
backed by a reference test, mark it experimental instead of leaving it unmarked.

## Known issues

[`ISSUES.md`](ISSUES.md) lists known limitations and development history. Numbers
such as `#533` in the source and documentation refer to that file, not to this
repository's issue tracker. If a problem you found matches an entry, mention its
number in your report.

## What makes a good bug report

Use the bug report form when you open an issue. It helps most when it contains:

- the package and its version (`pip show nw-tifem`, or the release you cloned);
- the Taichi version and backend (`TI_BACKEND`: `cpu`, `cuda`, `vulkan`), the
  precision (`ti.f32` or `ti.f64`), the operating system and the Python version;
- the **smallest config** that still shows the problem (the YAML, or a short
  script), ideally a trimmed copy of one of the demos in `examples/`;
- what you expected and what happened, with the full traceback or the relevant
  solver output;
- whether it also happens on the CPU backend. A problem that appears only on one
  backend or precision is a useful clue.

Please do not report a security problem in a public issue; see
[`SECURITY.md`](SECURITY.md).

## Pull request checklist

Before you open a pull request against `dev`:

- the tests for every member you touched pass, each in its own pytest run;
- `uvx ruff@0.15.10 format --check .` and `uvx ruff@0.15.10 check .` are clean;
- `python tools/check_dependency_graph.py` exits 0;
- documentation and examples are updated;
- the change is small and focused, with a message that says what and why.

## License

NumerixWeave is released under the [GNU Lesser General Public License, version 3
only](LICENSE) (LGPL-3.0-only). The LICENSE file holds the LGPL text followed by
the GNU General Public License version 3, on which the LGPL builds.
