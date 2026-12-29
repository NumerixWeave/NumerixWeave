"""Distributed TiFEM runs: admission, mesh decompositions, local meshes, output shards.

``parallel.decomposition: centroid_slab`` or ``recursive_bisection`` (experimental) cuts the
mesh into one piece of elements per rank. The modules here are host-side NumPy bookkeeping
that the manager calls; :mod:`.admission` imports nothing heavy, so the config schema can use
it. The mesh checks, the face tables and the piece construction are in
:mod:`tifem.Mesh.partition`.

- :mod:`.admission`: which configurations a decomposed run accepts, as a pure function of
  the config (the same answer on every rank).
- :mod:`.decomposition`: element labels by centroid, along one axis or by recursive bisection,
  and the node pieces built from them.
- :mod:`.local_mesh`: a rank's mesh arrays in piece order, its node and element sets and its
  boundary faces in local indices, and the check that a built mesh matches its piece.
- :mod:`.output`: per-rank output directories, partition shards and the run records.
- :mod:`.launch`: the rank program of ``python -m tifem.parallel <config.yaml>``.
"""
