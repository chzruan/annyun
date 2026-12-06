"""Halo density profiles (number-density form, normalized to unity)."""

from abc import ABC, abstractmethod
import numpy as np
from scipy.special import sici

from .concentration import ludlow, duffy08
from .cosmology import halo_radius


_C_MODELS = {
    "ludlow": lambda M, z, cosmo, halo_def: ludlow(M, z, cosmo),
    "duffy08": lambda M, z, cosmo, halo_def: duffy08(M, z, cosmo, halo_def=halo_def),
}


class Profile(ABC):
    """Normalized halo density profile interface (number density per halo).

    Implementations expose `u_r(r, logM, z, cosmo)` returning shape (N_M, N_r),
    and `u_k(k, logM, z, cosmo)` returning shape (N_M, N_k). ``u_r`` has
    inverse-volume units and must obey ``integral d^3r u_r = 1``; ``u_k`` is
    dimensionless with the matching zero-mode normalization ``u_k(0) = 1``.
    With the package's default distance unit these are ``(h/Mpc)^3`` and
    dimensionless, respectively.

    Note: the methods take (z, cosmo) rather than pre-computed (c, R_h) arrays.
    Subclasses are responsible for calling `self.c_and_R(logM, z, cosmo)`
    internally to obtain concentration and halo radius. This keeps HaloModel
    free of profile-internal parameters.
    """

    @abstractmethod
    def c_and_R(self, logM, z, cosmo):
        """Return (c(M), R_h(M)) arrays, both shape (N_M,)."""

    @abstractmethod
    def u_r(self, r, logM, z, cosmo):
        """Real-space profile, shape (N_M, N_r)."""

    @abstractmethod
    def u_k(self, k, logM, z, cosmo):
        """Fourier-space profile, shape (N_M, N_k)."""


def _mu(c):
    return np.log1p(c) - c / (1.0 + c)


class NFWProfile(Profile):
    """NFW profile of the satellites, cut at the halo radius.

    ``concentration_bias`` (eta, default 1): the satellites' concentration
    over the halo's, ``c_sat = eta * c(M)``. ``c_and_R`` returns the
    satellites' concentration, which is what the profile, its transform and
    the mock positions use; ``host_c_and_R`` returns the halo's own.
    """

    def __init__(self, c_model="duffy08", halo_def="200m", concentration_bias=1.0):
        if c_model not in _C_MODELS:
            raise ValueError(
                f"unknown c_model {c_model!r}; expected one of {list(_C_MODELS)}"
            )
        if halo_def not in {"200m", "200c", "vir"}:
            raise ValueError(
                f"unknown halo_def {halo_def!r}; expected '200m', '200c', or 'vir'"
            )
        concentration_bias = float(concentration_bias)
        if not np.isfinite(concentration_bias) or concentration_bias <= 0.0:
            raise ValueError("concentration_bias must be positive and finite")
        self.c_model = c_model
        self.halo_def = halo_def
        self.concentration_bias = concentration_bias

    def host_c_and_R(self, logM, z, cosmo):
        """The halo's own concentration and radius."""
        M = 10.0 ** np.asarray(logM)
        c = _C_MODELS[self.c_model](M, z, cosmo, self.halo_def)
        R = halo_radius(M, z, cosmo, halo_def=self.halo_def)
        return np.asarray(c), np.asarray(R)

    def c_and_R(self, logM, z, cosmo):
        """The satellites' concentration, ``concentration_bias`` times the halo's, and the halo radius."""
        c, R = self.host_c_and_R(logM, z, cosmo)
        # getattr: profiles saved before the parameter existed have none
        return np.asarray(c) * getattr(self, "concentration_bias", 1.0), R

    def u_r(self, r, logM, z, cosmo):
        c, R = self.c_and_R(logM, z, cosmo)
        r_s = (R / c)[:, None]
        R_h = R[:, None]
        mu_c = _mu(c)[:, None]
        r = np.asarray(r)[None, :]

        x = r / r_s
        mask = np.broadcast_to((r > 0) & (r <= R_h), (r_s * x).shape)
        denom = 4.0 * np.pi * r_s ** 3 * mu_c * x * (1.0 + x) ** 2
        # Evaluate the reciprocal only inside the support: r = 0 makes denom
        # vanish, and computing 1/0 first and masking afterwards is a division
        # by zero whose result is discarded.
        values = np.zeros(denom.shape, dtype=float)
        np.divide(1.0, denom, out=values, where=mask)
        return values

    def u_k(self, k, logM, z, cosmo):
        c, R = self.c_and_R(logM, z, cosmo)
        r_s = (R / c)[:, None]
        c_col = c[:, None]
        mu_c = _mu(c)[:, None]
        k = np.asarray(k)[None, :]

        eta = k * r_s
        eta_safe = np.where(eta == 0, 1e-300, eta)
        eta_1pc = (1.0 + c_col) * eta_safe
        Si_e, Ci_e = sici(eta_safe)
        Si_1, Ci_1 = sici(eta_1pc)

        term_sin = np.sin(eta_safe) * (Si_1 - Si_e)
        term_csc = np.sin(c_col * eta_safe) / eta_1pc
        term_cos = np.cos(eta_safe) * (Ci_1 - Ci_e)

        uk = (term_sin - term_csc + term_cos) / mu_c
        return np.where(eta == 0, 1.0, uk)
