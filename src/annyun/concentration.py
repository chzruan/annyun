"""Concentration–mass relations c(M, z).

All functions take M in M_sun/h and return dimensionless c.
"""

import numpy as np


_DUFFY08_COEFFS = {
    # halo_def: (A, B, C) for c = A * (M/2e12)^B * (1+z)^C — Duffy+2008 full sample.
    "200m": (10.14, -0.081, -1.01),
    "200c": (5.71, -0.084, -0.47),
    "vir":  (7.85, -0.081, -0.71),
}


def duffy08(M, z, cosmo, halo_def="200m"):
    """Duffy+2008 power-law c(M, z). `cosmo` accepted for API uniformity."""
    if halo_def not in _DUFFY08_COEFFS:
        raise ValueError(
            f"unknown halo_def {halo_def!r}; expected one of {list(_DUFFY08_COEFFS)}"
        )
    A, B, C = _DUFFY08_COEFFS[halo_def]
    M = np.asarray(M)
    return A * (M / 2.0e12) ** B * (1.0 + z) ** C


def ludlow(M, z, cosmo):
    """Ludlow+2016 c(M, z).

    Uses a hard-coded Planck-like sigma(M, z) fit and IS COSMOLOGY-INDEPENDENT
    by construction. The `cosmo` argument is accepted for API uniformity but
    not used. If your simulation uses a non-Planck cosmology and you need a
    cosmology-aware c-M relation, use `duffy08` instead (whose coefficients
    are also fixed but published per halo definition).
    """
    M = np.asarray(M, dtype=float)
    delta_sc = 1.686
    xi_inv = 1.0 / (M / 1e10)
    sig = 22.26 * xi_inv ** 0.292 / (
        1.0 + 1.53 * xi_inv ** 0.275 + 3.36 * xi_inv ** 0.198
    )
    nu = delta_sc / sig
    zp = 1.0 + z
    nu0 = (
        4.135
        - 0.564 * zp
        - 0.210 * zp ** 2
        + 0.0557 * zp ** 3
        - 0.00348 * zp ** 4
    )
    c0 = 3.395 * zp ** -0.215
    beta = 0.307 * zp ** 0.540
    g1 = 0.628 * zp ** -0.047
    g2 = 0.317 * zp ** -0.893
    return c0 * (nu / nu0) ** -g1 * (1.0 + (nu / nu0) ** (1.0 / beta)) ** (-beta * (g2 - g1))
