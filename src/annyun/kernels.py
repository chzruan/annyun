"""Stateless halo-model kernels — pure functions on numpy arrays.

Conventions
-----------
All mass integrals are trapezoidal on the provided `logM` grid (axis 0).
Shapes:
  logM        : (N_M,)
  dn_dlogM    : (N_M,)
  weight_M    : (N_M,) — e.g. N_c(M), NcNs(M), NsNs_m1(M)
  u_s_r       : (N_M, N_r)
  u_s_k       : (N_M, N_k)
  lambda_ss_r : (N_M, N_r)
  xi_hh       : (N_M, N_M, N_r)
  P_hh        : (N_M, N_M, N_k)
"""

import numpy as np


def _safe_inv(x):
    """Return 1/x, or NaN where x == 0.

    A component normalized by a vanishing tracer density is undefined, not
    zero: ``0/0`` is not a correlation function of zero, and reporting it as
    one is indistinguishable from a real null result. NaN matches how
    ``moments_from_densities`` and ``BinnedHaloModel.galaxy_clustering``
    already report bins they cannot define.

    The *total* stays well defined, because such a component enters weighted by
    the same vanishing density. Callers that combine components must therefore
    apply the weight before reading the value; see
    ``HaloModel.galaxy_clustering``.
    """
    return np.where(x == 0, np.nan, 1.0 / np.where(x == 0, 1.0, x))


def _one_halo_cs_mass_weight(dn_dlogM, NcNs, u_s_r):
    """Mass-resolved ordered central-satellite pair weight.

    The returned array excludes the explicit ``dlogM`` integration measure and
    has shape ``(N_M, N_r)``.  It is shared by the normalized real-space 2PCF
    kernel and the reusable pair-kernel layer.
    """
    return (np.asarray(dn_dlogM) * np.asarray(NcNs))[:, None] * np.asarray(u_s_r)


def _one_halo_ss_mass_weight(dn_dlogM, NsNs_m1, lambda_ss_r):
    """Mass-resolved ordered satellite-satellite pair weight."""
    return (
        np.asarray(dn_dlogM) * np.asarray(NsNs_m1)
    )[:, None] * np.asarray(lambda_ss_r)


def _integrate_one_halo_mass_weight(logM, mass_weight):
    """Integrate a mass-resolved one-halo weight over the canonical measure."""
    return np.trapezoid(mass_weight, logM, axis=0)


def _two_halo_occupation_weights(dn_dlogM, N_1, N_2):
    """Return the two ordered HMF--occupation factors for a two-halo pair."""
    dn_dlogM = np.asarray(dn_dlogM)
    return dn_dlogM * np.asarray(N_1), dn_dlogM * np.asarray(N_2)


def xi_1h_cs(logM, dn_dlogM, NcNs, u_s_r, n_c, n_s):
    """One-halo central-satellite term in r-space, shape (N_r,)."""
    mass_weight = _one_halo_cs_mass_weight(dn_dlogM, NcNs, u_s_r)
    integral = _integrate_one_halo_mass_weight(logM, mass_weight)
    return integral * (_safe_inv(n_c) * _safe_inv(n_s))


def xi_1h_ss(logM, dn_dlogM, NsNs_m1, lambda_ss_r, n_s):
    """One-halo satellite-satellite term in r-space, shape (N_r,)."""
    mass_weight = _one_halo_ss_mass_weight(dn_dlogM, NsNs_m1, lambda_ss_r)
    integral = _integrate_one_halo_mass_weight(logM, mass_weight)
    return integral * (_safe_inv(n_s) ** 2)


def double_mass_integral(logM, w1, w2, cube):
    """Integrate a pair field with the package's canonical mass measure.

    Computes

    ``∫∫ dlogM1 dlogM2 w1(M1) w2(M2) cube(M1, M2, x)``.

    `w1` is (N_M,) or (N_M, N_x); `w2` is (N_M,) or (N_M, N_x). `cube` is (N_M, N_M, N_x).
    """
    w1 = np.asarray(w1)
    w2 = np.asarray(w2)
    if w1.ndim == 1:
        w1 = w1[:, None]
    if w2.ndim == 1:
        w2 = w2[:, None]
    integrand = w1[:, None, :] * w2[None, :, :] * cube
    inner = np.trapezoid(integrand, logM, axis=1)
    return np.trapezoid(inner, logM, axis=0)


# Backward-compatible private name used by the original clustering kernels.
_double_mass_integral = double_mass_integral


def xi_2h_cc(logM, dn_dlogM, N_c, xi_hh, n_c):
    """Two-halo central-central term in r-space, shape (N_r,)."""
    w, _ = _two_halo_occupation_weights(dn_dlogM, N_c, N_c)
    integral = double_mass_integral(logM, w, w, xi_hh)
    inv = _safe_inv(n_c)
    return integral * inv * inv


def xi_2h_cross(logM, dn_dlogM, N_1, N_2, xi_hh, n_1, n_2):
    """Point-tracer two-halo cross term in r-space, shape (N_r,)."""
    w1, w2 = _two_halo_occupation_weights(dn_dlogM, N_1, N_2)
    integral = double_mass_integral(logM, w1, w2, xi_hh)
    return integral * (_safe_inv(n_1) * _safe_inv(n_2))


def P_2h_cs(logM, dn_dlogM, N_c, N_s, u_s_k, P_hh, n_c, n_s):
    """Two-halo central-satellite term in k-space, shape (N_k,)."""
    w1, w2_base = _two_halo_occupation_weights(dn_dlogM, N_c, N_s)
    w2 = w2_base[:, None] * u_s_k
    integral = double_mass_integral(logM, w1, w2, P_hh)
    return integral * (_safe_inv(n_c) * _safe_inv(n_s))


def P_2h_ss(logM, dn_dlogM, N_s, u_s_k, P_hh, n_s):
    """Two-halo satellite-satellite term in k-space, shape (N_k,)."""
    w_base, _ = _two_halo_occupation_weights(dn_dlogM, N_s, N_s)
    w = w_base[:, None] * u_s_k
    integral = double_mass_integral(logM, w, w, P_hh)
    inv = _safe_inv(n_s)
    return integral * inv * inv
