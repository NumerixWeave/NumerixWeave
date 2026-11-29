# _helpers/

Shared non-fixture utilities for the tiprpo tests. Tests never import other
test modules, so code two test files need goes here (or into `conftest.py` as
a fixture). pytest runs with `--import-mode=importlib`, so a test that uses a
helper must put this directory on `sys.path` itself.

Currently empty.
