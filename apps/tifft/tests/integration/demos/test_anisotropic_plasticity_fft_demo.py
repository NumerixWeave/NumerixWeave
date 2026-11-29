"""Published two-phase Hill48 FFT demo (``examples/fft/demos/07_anisotropic_plasticity``).

Runs the demo and checks every committed voxel's stress and peeq against an
independent rotated-Hill return-map oracle, and checks that the demo config
rejects an unregistered yield criterion.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from tifft.Sim_managers.config.schema import SimConfig

ROOT = Path(__file__).resolve().parents[5]
DEMO = ROOT / "examples/fft/demos/07_anisotropic_plasticity"


@pytest.mark.slow
def test_anisotropic_fft_example_commits_prescribed_macro_strain(tmp_path, record_property):
    spec = importlib.util.spec_from_file_location("aniso_fft_demo_run", DEMO / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.run_anisotropic_fft_demo(tmp_path)
    assert report["accepted"]
    assert report["behaviour_types"] == ["AssociativeAnisotropicPlasticityBlock"] * 2
    assert report["criterion_types"] == ["Hill48Criterion"] * 2
    with np.load(tmp_path / "committed.npz") as fields:
        strain = fields["strain"]
        np.testing.assert_allclose(
            strain.mean(axis=(0, 1, 2)),
            [[0.018, 0.007, 0.0], [0.007, -0.003, 0.0], [0.0, 0.0, 0.001]],
            rtol=0.0,
            atol=1.0e-10,
        )
        assert np.all(np.isfinite(fields["stress"]))
        assert np.max(fields["peeq"]) > 0.0
        assert set(np.unique(fields["phase"])) == {0, 1}
        assert not np.allclose(
            fields["stress"][fields["phase"] == 0].mean(axis=0),
            fields["stress"][fields["phase"] == 1].mean(axis=0),
        )

        # Independent full-tensor oracle checks every committed voxel, including
        # the rotated metric. Phase contrast alone cannot detect ignored Hill/R.
        oracle_spec = importlib.util.spec_from_file_location(
            "aniso_hill_oracle", ROOT / "libs/ticonstit/tests/_helpers/aniso_sym_ref.py"
        )
        oracle = importlib.util.module_from_spec(oracle_spec)
        oracle_spec.loader.exec_module(oracle)
        cards = yaml.safe_load((DEMO / "config.yaml").read_text(encoding="utf-8"))["materials"]
        errors, ignored_rotation, ignored_hill = [], [], []
        for index in np.ndindex(fields["phase"].shape):
            card = cards[int(fields["phase"][index])]
            plastic = card["Plastic"]

            def hardening(p, card=plastic):
                sigma0, K, n, p0 = (card[k] for k in ("sigma0", "K", "n", "p0"))
                return sigma0 + K * ((p + p0) ** n - p0**n), K * n * (p + p0) ** (n - 1)

            mu = card["Elastic"]["G"]
            lam = card["Elastic"]["K"] - 2 * mu / 3
            coefficients = tuple(card["Criterion"]["params"][key] for key in "FGHLMN")
            rotation = np.array(
                card.get("orientation", {"palette": [{"R": np.eye(3)}]})["palette"][0]["R"]
            )
            expected = oracle.HillReference(
                lam, mu, coefficients, hardening, R=rotation
            ).return_map(strain[index], 0.0)
            wrong_r = oracle.HillReference(lam, mu, coefficients, hardening).return_map(
                strain[index], 0.0
            )
            wrong_hill = oracle.HillReference(
                lam, mu, (0.5, 0.5, 0.5, 1.5, 1.5, 1.5), hardening
            ).return_map(strain[index], 0.0)
            assert expected["converged"] and wrong_r["converged"] and wrong_hill["converged"]
            np.testing.assert_allclose(
                fields["stress"][index], expected["sigma"], rtol=2e-7, atol=3e-5
            )
            np.testing.assert_allclose(fields["peeq"][index], expected["p"], rtol=1e-6, atol=1e-9)
            errors.append(float(np.max(np.abs(fields["stress"][index] - expected["sigma"]))))
            ignored_rotation.append(float(np.max(np.abs(expected["sigma"] - wrong_r["sigma"]))))
            ignored_hill.append(float(np.max(np.abs(expected["sigma"] - wrong_hill["sigma"]))))
        assert max(ignored_rotation) > 0.1
        assert max(ignored_hill) > 1.0
        report.update(
            stress_reference_error_inf=max(errors),
            ignored_rotation_separation=max(ignored_rotation),
            ignored_hill_separation=max(ignored_hill),
        )
        (tmp_path / "reference_checks.json").write_text(json.dumps(report, indent=2) + "\n")
        record_property("aniso_fft_demo_receipt", json.dumps(report))


def test_example_rejects_unknown_criterion():
    raw = yaml.safe_load((DEMO / "config.yaml").read_text(encoding="utf-8"))
    raw["materials"][1]["Criterion"]["model"] = "not_a_registered_criterion"
    with pytest.raises(ValueError):
        SimConfig.model_validate(raw)
