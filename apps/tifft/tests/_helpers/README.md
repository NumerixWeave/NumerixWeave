Shared non-fixture test utilities for tifft.
Tests must never import other tests — put helpers here.

``combo_fixtures.py`` is the composite-boxel fixture matrix: capability
tags, ``requires()``, numpy builders, and the mutation ledger; its module
docstring describes the matrix.

``combo_builders.py`` holds the shared tifft-aware attach helpers used
by L4/L5/L6/L7 (``build_combo``, ``combo_output_bridge``, …). Keep live
``MaterialDomainManager`` attach out of ``combo_fixtures.py``.

``combo_campaign.py`` is the fine / majority-coarse / ComBo comparison
and CPU performance recorder. Examples must not import it.

``combo_finite_campaign.py`` is the FINITE-STRAIN twin of
``combo_campaign.py`` (Plan-2 F7): the shared ``finite_bridge``
builder for ComBo and ordinary finite lattices, the analytic laminate
and spherical-inclusion geometry builders, the phase-average and
Cauchy measurements, and ``run_four_phase_finite_campaign``. It reuses
``combo_campaign``'s majority vote so the tie rule stays singular.
``load_frozen_finite_contract()`` loads the F0 contract registry from
the ticonstit test tree by file, since it is not on tifft's sys.path.
Examples must not import it.
