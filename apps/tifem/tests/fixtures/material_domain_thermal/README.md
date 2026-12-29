# Material-domain thermal fixtures

Data read by the thermal integration tests in `apps/tifem/tests/integration/thermal/`.

- `references/`: independent reference trajectories (`*_reference.json`) and the acceptance
  bounds the tests compare against (`*_acceptance_bounds.json`) for the conductivity,
  radiation, coupled free-displacement and coupled owner-initial-temperature cases.
  `coupled_free_reference.json` is the output of `_helpers/coupled_free_reference.py`
  (`python -m _helpers.coupled_free_reference` from `apps/tifem/tests`), and
  `coupled_owner_ic_reference.json` of `_helpers/coupled_owner_ic_reference.py`
  (`python -m _helpers.coupled_owner_ic_reference`). Regenerate both when the PowerLaw law
  changes. The generators of the other reference files are not shipped; those files are
  fixed data.
- `legacy_checkpoints/<case>/`: checkpoint archives written by earlier checkpoint writers,
  whose identity lacks an entry the current layout requires. Each holds the `metadata.json` and `fields.npz` of one step;
  the archive is stored as `fields.npz.data` because `*.npz` is ignored repository-wide.
  The tests copy both files into a `step_*` directory and check that the current reader
  refuses the archive. Keep these files byte-identical: their identity hashes are part of
  what is tested.
