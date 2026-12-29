"""Distributed runs of tifft: one rank per process, the grid cut along x into slabs.

The decomposition is the experimental config field ``parallel.decomposition``. The rank count and
the devices come from the launcher, not from the config.

- :mod:`tifft.parallel.admission`: which configurations a decomposition accepts. It imports
  neither Taichi nor tidist, because the config schema calls it;
- :mod:`tifft.parallel.runtime`: what one rank holds for a whole run: the agreed admission, the
  slab, the transform, the reductions of the Krylov solver and the check after every step;
- :mod:`tifft.parallel.output`: output in one file per rank, field and step, with an index;
- :mod:`tifft.parallel.export`: the files of a serial run from those shards
  (``python -m tifft.parallel.export``);
- :mod:`tifft.parallel.launch`: the distributed entry point (``python -m tifft.parallel``).

The voxel state and the transform themselves are in :mod:`tifft.domains.slab_state` and
:mod:`tifft.Math.distributed_fft`.
"""
