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


def _double_mass_integral(logM, w1, w2, cube):
    """∫∫ dlogM1 dlogM2 · w1[i] * w2[j] * cube[i, j, :] → shape (cube.shape[2],).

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


def xi_2h_cc(logM, dn_dlogM, N_c, xi_hh, n_c):
    """Two-halo central-central term in r-space, shape (N_r,)."""
    w = dn_dlogM * N_c
    integral = _double_mass_integral(logM, w, w, xi_hh)
    inv = _safe_inv(n_c)
    return integral * inv * inv


def P_2h_cs(logM, dn_dlogM, N_c, N_s, u_s_k, P_hh, n_c, n_s):
    """Two-halo central-satellite term in k-space, shape (N_k,)."""
    w1 = dn_dlogM * N_c
    w2 = (dn_dlogM * N_s)[:, None] * u_s_k
    integral = _double_mass_integral(logM, w1, w2, P_hh)
    return integral * (_safe_inv(n_c) * _safe_inv(n_s))


def P_2h_ss(logM, dn_dlogM, N_s, u_s_k, P_hh, n_s):
    """Two-halo satellite-satellite term in k-space, shape (N_k,)."""
    w = (dn_dlogM * N_s)[:, None] * u_s_k
    integral = _double_mass_integral(logM, w, w, P_hh)
    inv = _safe_inv(n_s)
    return integral * inv * inv
