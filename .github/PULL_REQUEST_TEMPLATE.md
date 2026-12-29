<!-- Outside pull requests target the `dev` branch. See CONTRIBUTING.md for how contributions travel into a release. First-time contributors sign the CLA (CLA.md) through the link the CLA Assistant bot posts. -->

## What changed and why

## Package

- [ ] ticonstit
- [ ] tisolvers
- [ ] tiprpo
- [ ] tifem
- [ ] tifft
- [ ] tipf
- [ ] other (tools, docs, examples)

## Tests run

One pytest invocation per member. List what you ran:

- [ ] `uv run pytest libs/ticonstit/tests -q`
- [ ] `uv run pytest libs/tisolvers/tests -q`
- [ ] `uv run pytest libs/tiprpo/tests -q`
- [ ] `uv run pytest apps/tifem/tests -q`
- [ ] `uv run pytest apps/tifft/tests -q`
- [ ] `uv run pytest apps/tipf/tests -q`
- [ ] `uv run pytest tools/tests -q`

Backend and precision used (CI is CPU-only):

## Checks

- [ ] `uvx ruff@0.15.10 format --check .` and `uvx ruff@0.15.10 check .` are clean
- [ ] `python tools/check_dependency_graph.py` exits 0
- [ ] A bug fix includes a regression test
- [ ] Documentation and examples are updated
- [ ] If the change touches a GPU path, I say so here (CUDA is validated offline by the maintainers):
