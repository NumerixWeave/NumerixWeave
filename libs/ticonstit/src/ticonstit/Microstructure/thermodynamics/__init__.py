"""Thermodynamic data and code generation for ``ticonstit.Microstructure``.

``generators/`` emits Taichi source strings with SymPy only (no taichi import);
``generated/`` holds their output (do not edit by hand, regenerate with
``tools/regenerate_thermodynamics.py``); ``pycalphad_bridge`` is an unimplemented
CALPHAD stub.
"""
