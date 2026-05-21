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
    """Return 1/x but 0 where x == 0."""
    return np.where(x == 0, 0.0, 1.0 / np.where(x == 0, 1.0, x))


def xi_1h_cs(logM, dn_dlogM, NcNs, u_s_r, n_c, n_s):
    """One-halo central-satellite term in r-space, shape (N_r,)."""
    weight = (dn_dlogM * NcNs)[:, None]
    integrand = weight * u_s_r
    integral = np.trapezoid(integrand, logM, axis=0)
    return integral * (_safe_inv(n_c) * _safe_inv(n_s))


def xi_1h_ss(logM, dn_dlogM, NsNs_m1, lambda_ss_r, n_s):
    """One-halo satellite-satellite term in r-space, shape (N_r,)."""
    weight = (dn_dlogM * NsNs_m1)[:, None]
    integrand = weight * lambda_ss_r
    integral = np.trapezoid(integrand, logM, axis=0)
    return integral * (_safe_inv(n_s) ** 2)
