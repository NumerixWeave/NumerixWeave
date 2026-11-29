def K_G_from_E_nu(E, nu):
    """Bulk and shear modulus ``(K, G)`` from Young's modulus and Poisson's ratio."""
    K = E / (3.0 * (1.0 - 2.0 * nu))
    G = E / (2.0 * (1.0 + nu))
    return K, G


def E_nu_from_K_G(K, G):
    """Young's modulus and Poisson's ratio ``(E, nu)`` from bulk and shear modulus."""
    E = 9.0 * K * G / (3.0 * K + G)
    nu = (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G))
    return E, nu
