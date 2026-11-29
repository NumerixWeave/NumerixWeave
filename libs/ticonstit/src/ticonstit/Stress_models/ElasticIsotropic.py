import numpy as np
import taichi as ti


def hooke_stress_host(strain, lame, mu):
    """Host/NumPy twin of ``ElasticIsotropic.apply_C``: ``lame tr(sym eps) I + 2 mu sym eps``.

    Vectorized over leading batch dims of a ``(..., 3, 3)`` array; exists because
    ``@ti.func`` methods only run in kernel scope (INV-IMP-4: the law lives here).
    """
    strain = np.asarray(strain, dtype=np.float64)
    sym_strain = 0.5 * (strain + np.swapaxes(strain, -1, -2))
    trace = np.trace(sym_strain, axis1=-2, axis2=-1)
    identity = np.eye(3, dtype=np.float64)
    return float(lame) * trace[..., None, None] * identity + 2.0 * float(mu) * sym_strain


@ti.data_oriented
class ElasticIsotropic:
    def __init__(self, params: dict, ti_type=ti.f64):
        self.float_ti = ti_type
        self.E = float(params["E"]) if "E" in params else 0.0
        self.nu = float(params["nu"]) if "nu" in params else 0.0
        self.rho = float(params["rho"]) if "rho" in params else 0.0
        if self.E == 0.0:
            print("Warning: Elastic modulus E is not defined or zero!")
        if self.nu == 0.0:
            print("Warning: Poisson's ratio nu is not defined or zero!")
        if self.rho == 0.0:
            print("Warning: Density rho is not defined or zero!")
        self.Lame = self.nu * self.E / ((self.nu + 1.0) * (1.0 - 2.0 * self.nu))
        self.mu = self.E / (2.0 * (1.0 + self.nu))
        self.K = self.E / (3.0 * (1.0 - 2.0 * self.nu))

    @ti.func
    def get_Lmat(self, is_eng):
        L1L2 = self.Lame + 2 * self.mu
        shearV = is_eng * self.mu
        Lmat = ti.Matrix(
            [
                [L1L2, self.Lame, self.Lame, 0.0, 0.0, 0.0],
                [self.Lame, L1L2, self.Lame, 0.0, 0.0, 0.0],
                [self.Lame, self.Lame, L1L2, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, shearV, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, shearV, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, shearV],
            ],
            self.float_ti,
        )
        return Lmat

    @ti.func
    def apply_C(self, t):
        """Isotropic small-strain stiffness on a 3x3 tensor: ``Lame tr(t) I + 2 mu sym(t)``.

        Used for both the stress (``t = eps``) and the tangent action (``t = d eps``)
        by FFT kernels (INV-IMP-4).
        """
        I3 = ti.Matrix.identity(self.float_ti, 3)
        return self.Lame * t.trace() * I3 + 2.0 * self.mu * (0.5 * (t + t.transpose()))
