"""Distributed TiFEM runs: admission, centroid-slab decomposition, local meshes, output shards.

``parallel.decomposition: centroid_slab`` (experimental) cuts the mesh into one piece of
elements per rank. The modules here are host-side NumPy bookkeeping that the manager calls;
:mod:`.admission` imports nothing heavy, so the config schema can use it. The HEX8 checks and
the piece construction are in :mod:`tifem.Mesh.partition`.

- :mod:`.admission`: which configurations the decomposition accepts, as a pure function of
  the config (the same answer on every rank).
- :mod:`.decomposition`: element labels by centroid along an axis and the node pieces built
  from them.
- :mod:`.local_mesh`: a rank's mesh arrays in piece order, its node and element sets in local
  indices, and the check that a configured mesh matches its piece.
- :mod:`.output`: per-rank output directories, partition shards and the run records.
"""
