# integration/

Tests that wire several tiprpo components together (for example a factory, a
relaxation engine and a pattern seeder, or the composite-boxel assembler with
its HDF5 writer and CLI). Tests that need another workspace member belong in
the repo-root `tests/cross_package/` instead.

`test_pairwise_combo_bundle_hdf5.py` assembles the `_fixtures/composite_boxel`
fixtures into a validated bundle HDF5 and runs the same assembly from a YAML
config through the CLI.
