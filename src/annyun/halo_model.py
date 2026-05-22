"""HaloModel orchestrator: ingest user arrays, precompute derived quantities."""

import warnings
import numpy as np

from .ft import xi2pk_along_axis, pk2xi_along_axis, paired_k_from_r
from .grids import validate_grids
from .profiles import Profile
from .kernels import xi_1h_cs, xi_1h_ss, xi_2h_cc, P_2h_cs, P_2h_ss
from .result import ClusteringResult


class HaloModel:
    """One redshift, one cosmology, one logM grid — all derived quantities eager-cached.

    Parameters
    ----------
    cosmo : astropy FlatLambdaCDM (or compatible)
    z : float
    logM : (N_M,)
    dn_dlogM : (N_M,)  HMF on the logM grid, (Mpc/h)^-3
    r : (N_r,)  log-spaced, comoving Mpc/h
    xi_hh : (N_M, N_M, N_r)  symmetric in axes 0,1
    profile : Profile instance
    k : (N_k,) optional; defaults to mcfit-paired grid from r.
    """

    def __init__(self, *, cosmo, z, logM, dn_dlogM, r, xi_hh, profile, k=None):
        validate_grids(logM=logM, r=r, k=k)
        logM = np.asarray(logM, dtype=float)
        dn_dlogM = np.asarray(dn_dlogM, dtype=float)
        r = np.asarray(r, dtype=float)
        xi_hh = np.asarray(xi_hh, dtype=float)

        N_M = logM.size
        N_r = r.size
        if dn_dlogM.shape != (N_M,):
            raise ValueError(f"dn_dlogM has shape {dn_dlogM.shape}; expected ({N_M},)")
        if xi_hh.shape != (N_M, N_M, N_r):
            raise ValueError(
                f"xi_hh has shape {xi_hh.shape}; expected ({N_M}, {N_M}, {N_r})"
            )
        if not isinstance(profile, Profile):
            raise TypeError("profile must be an annyun.Profile instance")
        if np.any(dn_dlogM < 0):
            warnings.warn("dn_dlogM has negative entries", UserWarning, stacklevel=2)
        if np.any(np.isnan(dn_dlogM)):
            warnings.warn("dn_dlogM has NaN entries", UserWarning, stacklevel=2)

        # symmetrize xi_hh
        sym = 0.5 * (xi_hh + xi_hh.transpose(1, 0, 2))
        asym = np.max(np.abs(xi_hh - sym))
        scale = np.max(np.abs(xi_hh)) + 1e-300
        if asym / scale > 1e-3:
            raise ValueError(
                f"xi_hh asymmetric beyond tolerance: max|delta|/max|xi| = {asym/scale:.2e}"
            )
        xi_hh = sym

        if k is None:
            k = paired_k_from_r(r)
        else:
            k = np.asarray(k, dtype=float)

        # eager precompute
        c_arr, R_h_arr = profile.c_and_R(logM, z, cosmo)
        u_s_r = profile.u_r(r, logM, z, cosmo)
        u_s_k = profile.u_k(k, logM, z, cosmo)

        k_paired, P_hh_k = xi2pk_along_axis(r, xi_hh, axis=-1)
        if k_paired.size != k.size or not np.allclose(k_paired, k):
            log_k_paired = np.log(k_paired)
            log_k = np.log(k)
            P_hh_k_interp = np.empty((N_M, N_M, k.size))
            for i in range(N_M):
                for j in range(N_M):
                    P_hh_k_interp[i, j] = np.interp(log_k, log_k_paired, P_hh_k[i, j])
            P_hh_k = P_hh_k_interp

        r_paired, lambda_ss_r = pk2xi_along_axis(k, u_s_k ** 2, axis=-1)
        if r_paired.size != r.size or not np.allclose(r_paired, r):
            log_r_paired = np.log(r_paired)
            log_r = np.log(r)
            lam_interp = np.empty((N_M, r.size))
            for i in range(N_M):
                lam_interp[i] = np.interp(log_r, log_r_paired, lambda_ss_r[i])
            lambda_ss_r = lam_interp

        # store
        self.cosmo = cosmo
        self.z = z
        self.logM = logM
        self.dn_dlogM = dn_dlogM
        self.r = r
        self.k = k
        self.xi_hh = xi_hh
        self.profile = profile
        self.c_arr = c_arr
        self.R_h_arr = R_h_arr
        self.u_s_r = u_s_r
        self.u_s_k = u_s_k
        self.lambda_ss_r = lambda_ss_r
        self.P_hh_k = P_hh_k

    def number_densities(self, hod):
        """Return (n_c, n_s, n_g) for this HOD."""
        N_c = hod.N_c(self.logM)
        N_s = hod.N_s(self.logM)
        n_c = float(np.trapezoid(self.dn_dlogM * N_c, self.logM))
        n_s = float(np.trapezoid(self.dn_dlogM * N_s, self.logM))
        return n_c, n_s, n_c + n_s

    def galaxy_clustering(self, hod):
        """Totals and per-component decomposition (in both r and k)."""
        N_c = hod.N_c(self.logM)
        N_s = hod.N_s(self.logM)
        NcNs = hod.NcNs(self.logM)
        NsNs_m1 = hod.NsNs_minus_1(self.logM)

        n_c, n_s, n_g = self.number_densities(hod)
        f_c = n_c / n_g if n_g > 0 else 0.0
        f_s = n_s / n_g if n_g > 0 else 0.0

        # 1h terms in r-space
        xi_1cs = xi_1h_cs(self.logM, self.dn_dlogM, NcNs, self.u_s_r, n_c=n_c, n_s=n_s)
        xi_1ss = xi_1h_ss(self.logM, self.dn_dlogM, NsNs_m1, self.lambda_ss_r, n_s=n_s)

        # 2h_cc in r-space
        xi_2cc = xi_2h_cc(self.logM, self.dn_dlogM, N_c, self.xi_hh, n_c=n_c)

        # 2h cs / ss in k-space
        P_2cs = P_2h_cs(self.logM, self.dn_dlogM, N_c, N_s, self.u_s_k, self.P_hh_k,
                        n_c=n_c, n_s=n_s)
        P_2ss = P_2h_ss(self.logM, self.dn_dlogM, N_s, self.u_s_k, self.P_hh_k, n_s=n_s)

        # FT each component to fill out the other domain
        _, P_1cs = xi2pk_along_axis(self.r, xi_1cs)
        _, P_1ss = xi2pk_along_axis(self.r, xi_1ss)
        _, P_2cc = xi2pk_along_axis(self.r, xi_2cc)
        _, xi_2cs = pk2xi_along_axis(self.k, P_2cs)
        _, xi_2ss = pk2xi_along_axis(self.k, P_2ss)

        # regrid onto user's k/r if mcfit's paired grids differ
        P_1cs = self._regrid_k(P_1cs)
        P_1ss = self._regrid_k(P_1ss)
        P_2cc = self._regrid_k(P_2cc)
        xi_2cs = self._regrid_r(xi_2cs)
        xi_2ss = self._regrid_r(xi_2ss)

        xi_gg = (
            f_c ** 2 * xi_2cc
            + 2.0 * f_c * f_s * (xi_1cs + xi_2cs)
            + f_s ** 2 * (xi_1ss + xi_2ss)
        )
        P_gg = (
            f_c ** 2 * P_2cc
            + 2.0 * f_c * f_s * (P_1cs + P_2cs)
            + f_s ** 2 * (P_1ss + P_2ss)
        )

        return ClusteringResult(
            r=self.r, k=self.k,
            n_c=n_c, n_s=n_s, n_g=n_g, f_c=f_c, f_s=f_s,
            xi_gg=xi_gg,
            xi_1h_cs=xi_1cs, xi_1h_ss=xi_1ss,
            xi_2h_cc=xi_2cc, xi_2h_cs=xi_2cs, xi_2h_ss=xi_2ss,
            P_gg=P_gg,
            P_1h_cs=P_1cs, P_1h_ss=P_1ss,
            P_2h_cc=P_2cc, P_2h_cs=P_2cs, P_2h_ss=P_2ss,
        )

    def _regrid_k(self, arr):
        """If FT returned a paired k-grid different from self.k, log-log interpolate."""
        paired = paired_k_from_r(self.r)
        if paired.size == self.k.size and np.allclose(paired, self.k):
            return arr
        return np.interp(np.log(self.k), np.log(paired), arr)

    def _regrid_r(self, arr):
        from .ft import paired_r_from_k
        paired = paired_r_from_k(self.k)
        if paired.size == self.r.size and np.allclose(paired, self.r):
            return arr
        return np.interp(np.log(self.r), np.log(paired), arr)
