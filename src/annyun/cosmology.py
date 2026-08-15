"""Cosmology utilities in h-units (comoving Mpc/h, M_sun/h)."""

import numpy as np

# Critical density today in (M_sun/h) / (Mpc/h)^3.
# h-independent in h-units.
RHO_CRIT_0 = 2.77536627e11


def _e_squared(omega_m, z):
    """E(z)^2 = H(z)^2 / H_0^2 for a flat matter + Lambda cosmology."""
    return omega_m * (1.0 + z) ** 3 + (1.0 - omega_m)


def _E2(cosmo, z):
    """E(z)^2 = H(z)^2 / H_0^2 for FlatLambdaCDM."""
    return _e_squared(cosmo.Om0, z)


def rho_mean_comoving(cosmo, z=0.0):
    """Comoving mean matter density [(M_sun/h)/(Mpc/h)^3]. Constant in z."""
    return cosmo.Om0 * RHO_CRIT_0


def rho_crit_comoving(cosmo, z):
    """Comoving critical density at z [(M_sun/h)/(Mpc/h)^3]."""
    return RHO_CRIT_0 * _E2(cosmo, z) / (1.0 + z) ** 3


def _delta_vir(omega_m, z):
    """Bryan & Norman 1998 virial overdensity wrt rho_crit_physical(z)."""
    Om_z = omega_m * (1.0 + z) ** 3 / _e_squared(omega_m, z)
    x = Om_z - 1.0
    return 18.0 * np.pi ** 2 + 82.0 * x - 39.0 * x ** 2


def _bryan_norman_delta_vir(cosmo, z):
    """Bryan & Norman 1998 virial overdensity wrt rho_crit_physical(z)."""
    return _delta_vir(cosmo.Om0, z)


def halo_radius_from_omega_m(M, z, omega_m, halo_def="200m"):
    """Comoving halo radius in Mpc/h from ``Omega_m`` alone.

    Callers holding a raw cosmology vector -- an emulator ``theta``, say --
    rather than a cosmology object use this directly; :func:`halo_radius`
    delegates to it, so the overdensity conventions and the critical density
    are defined once for the package.

    Parameters
    ----------
    M : scalar or ndarray
        Halo mass in M_sun/h.
    z : float
    omega_m : float
    halo_def : {'200m', '200c', 'vir'}
    """
    if halo_def == "200m":
        delta = 200.0
        rho_ref = omega_m * RHO_CRIT_0
    elif halo_def == "200c":
        delta = 200.0
        rho_ref = RHO_CRIT_0 * _e_squared(omega_m, z) / (1.0 + z) ** 3
    elif halo_def == "vir":
        delta = _delta_vir(omega_m, z)
        rho_ref = RHO_CRIT_0 * _e_squared(omega_m, z) / (1.0 + z) ** 3
    else:
        raise ValueError(f"unknown halo_def {halo_def!r}; expected '200m', '200c', or 'vir'")

    return np.cbrt(3.0 * np.asarray(M) / (4.0 * np.pi * delta * rho_ref))


def halo_radius(M, z, cosmo, halo_def="200m"):
    """Comoving halo radius in Mpc/h.

    Parameters
    ----------
    M : scalar or ndarray
        Halo mass in M_sun/h.
    z : float
    cosmo : astropy FlatLambdaCDM
    halo_def : {'200m', '200c', 'vir'}
    """
    return halo_radius_from_omega_m(M, z, cosmo.Om0, halo_def=halo_def)
