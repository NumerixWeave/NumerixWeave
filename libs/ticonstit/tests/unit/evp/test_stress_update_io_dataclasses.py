"""``EVP_Uni`` stress-update I/O factories: neutral defaults (Jn = 1, no damage,
30 iterations) and the PF / EOS variants carrying their extra fields."""

import gc

import pytest
import taichi as ti


@pytest.fixture(scope="module")
def evp():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    from ticonstit import EVP_Uni

    yield EVP_Uni
    gc.collect()
    ti.reset()


def test_stress_update_input_factories(evp):
    out = ti.field(ti.f64, shape=7)

    @ti.kernel
    def build():
        D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ti.f64)
        stress = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ti.f64)
        base = evp.make_stress_update_input(D, stress, 0.0, 293.0, 1e-6)
        out[0] = base.Jn
        out[1] = base.d_s
        out[2] = ti.cast(base.max_iter, ti.f64)
        pf = evp.make_stress_update_input_with_pf(D, stress, 0.0, 293.0, 1e-6, 0.3, 0.7)
        out[3] = pf.d_s
        out[4] = pf.d_t
        eos = evp.make_stress_update_input_with_eos(
            D, stress, 0.0, 293.0, 1e-6, 0.0, 0.0, 0.95, 5000.0, 0.0
        )
        out[5] = eos.Jn
        out[6] = eos.int_energy

    build()
    jn, d_s, max_iter, pf_ds, pf_dt, eos_jn, eos_e = out.to_numpy()
    assert jn == pytest.approx(1.0, abs=1e-12)
    assert d_s == pytest.approx(0.0, abs=1e-12)
    assert max_iter == 30
    assert pf_ds == pytest.approx(0.3, abs=1e-12)
    assert pf_dt == pytest.approx(0.7, abs=1e-12)
    assert eos_jn == pytest.approx(0.95, abs=1e-12)
    assert eos_e == pytest.approx(5000.0, abs=1e-12)


def test_stress_update_output_default(evp):
    out = ti.field(ti.f64, shape=3)

    @ti.kernel
    def build():
        o = evp.make_stress_update_output_default()
        out[0] = o.Jnp1
        out[1] = o.p_eos
        out[2] = ti.cast(o.converged, ti.f64)

    build()
    jnp1, p_eos, converged = out.to_numpy()
    assert jnp1 == pytest.approx(1.0, abs=1e-12)
    assert p_eos == pytest.approx(0.0, abs=1e-12)
    assert converged == 0  # not converged until a stress update runs
