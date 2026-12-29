"""Distributed runs of tipf: one rank per process, the grid cut along x into slabs.

Admitted today: ``binary_allen_cahn`` and ``multiphase_kks`` with ``explicit_fd`` (KKS also with
cubic anisotropy in 2-D) and, isotropic, with ``implicit_fd``, and ``binary_allen_cahn`` with
``imex_fd`` (:mod:`tipf.parallel.admission`). The pieces:

- :mod:`tipf.parallel.admission`: which configurations a decomposition accepts (Taichi-free,
  used by the config schema);
- :mod:`tipf.parallel.slab`: the x-slab partition of a config, ghost-plane refresh before
  each stage that reads a neighbour, the per-step collective status, and owned-slab
  gather/scatter;
- :mod:`tipf.parallel.imex`: the distributed Helmholtz operator and the IMEX step (a Krylov
  solve with the run's reductions, lifted Dirichlet);
- :mod:`tipf.parallel.implicit`: the field operations of a backward-Euler step on a slab,
  under tisolvers' Newton-Krylov solver, and of the linearly implicit KKS concentration solve;
- :mod:`tipf.parallel.output`: sharded field dumps (NPZ shards or VTI pieces with a
  ``.pvti`` index), the sharded handoff, versioned manifests and run records, written
  collectively in bounded memory (:mod:`tipf.parallel.staging`,
  :mod:`tipf.parallel.shard_io`);
- :mod:`tipf.parallel.export`: the streaming compatibility export of the shards to the
  single-file archives of a serial run (``python -m tipf.parallel.export``);
- :mod:`tipf.parallel.launch`: the distributed entry point (``python -m tipf.parallel``).

The decomposition is the experimental config field ``parallel.decomposition``; the rank
count and device binding come from the launcher, not the config. Submodules are imported
on demand so that validating a config never imports Taichi.
"""
