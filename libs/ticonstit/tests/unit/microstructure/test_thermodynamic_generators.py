"""The dilute thermodynamic source generator emits parseable Python modules."""

import ast

from ticonstit.Microstructure.thermodynamics.generators.dilute import generate


def test_dilute_generator_returns_valid_python_sources():
    generated = generate(3, 1)

    assert generated
    assert all(isinstance(filename, str) for filename in generated)
    assert all(isinstance(source, str) for source in generated.values())
    for source in generated.values():
        ast.parse(source)
