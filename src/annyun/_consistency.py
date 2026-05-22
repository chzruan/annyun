"""Mock-vs-theory consistency pipeline.

Depends on halocat (catalogue + property loaders) and pycorr (2PCF
measurement). Import lazily so `import annyun.populate` does not pull
these in.
"""

import numpy as np


def _fiducial_cosmo(gravity="LCDM", imodel=0):
    """Return an astropy FlatLambdaCDM built from halocat's fiducial θ."""
    from astropy.cosmology import FlatLambdaCDM
    from halocat.cosmology import get_cosmology

    th = get_cosmology(gravity, imodel)
    return FlatLambdaCDM(H0=100.0 * th["h"], Om0=th["Omega_m"])


def annyun_ingredients_from_halocat(
    gravity="LCDM",
    redshift=0.25,
    imodel=0,
    iboxes=range(1, 11),
):
    """Average HMF and ξ_hh over halocat realisations; assemble HaloModel inputs.

    Returns
    -------
    dict with:
      'logM'     : (N_M,)             — bin centres from halocat's XiHH static grid
      'dn_dlogM' : (N_M,)             — ibox-mean HMF interpolated onto logM
      'r'        : (N_r,)             — halocat's ξ_hh r grid (bin centres)
      'xi_hh'    : (N_M, N_M, N_r)    — ibox-mean ξ_hh, symmetrized

    Notes
    -----
    Uses halocat's static XiHH mass-bin grid as the output `logM` grid.
    The HMF (which lives on its own bin grid) is interpolated onto the
    XiHH mid-points via log–log linear interp. Empty/NaN ξ_hh entries
    are treated as zero before averaging.
    """
    from halocat import HMFLoader, XiHHLoader

    iboxes = list(iboxes)

    # --- ξ_hh: shape (G=1, Z=1, M=1, B=N_box, P, K) ---
    xi_loader = XiHHLoader()
    xi_grid = xi_loader.get_grid(
        gravities=[gravity], redshifts=[redshift],
        imodels=[imodel], iboxes=iboxes,
    )
    r_edges = np.asarray(xi_grid["r_edges"])
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    mass_bins = np.asarray(xi_grid["mass_bins"])          # (P_bins, 2)
    pair_indices = np.asarray(xi_grid["pair_indices"])    # (P, 2)
    xi_per_pair = np.asarray(xi_grid["xi"])               # (1,1,1,B,P,K)

    # NaN → 0 before averaging.
    xi_per_pair = np.where(np.isnan(xi_per_pair), 0.0, xi_per_pair)
    xi_mean = xi_per_pair[0, 0, 0].mean(axis=0)           # (P, K)

    N_M = mass_bins.shape[0]
    N_r = r_centers.size
    cube = np.zeros((N_M, N_M, N_r), dtype=float)
    for p, (i, j) in enumerate(pair_indices):
        i, j = int(i), int(j)
        cube[i, j] = xi_mean[p]
        cube[j, i] = xi_mean[p]
    # Symmetrize (already symmetric, enforce for safety).
    cube = 0.5 * (cube + cube.transpose(1, 0, 2))

    logM = 0.5 * (mass_bins[:, 0] + mass_bins[:, 1])

    # --- HMF: shape (1,1,1,B,K_hmf) ---
    hmf_loader = HMFLoader()
    hmf_grid = hmf_loader.get_grid(
        gravities=[gravity], redshifts=[redshift],
        imodels=[imodel], iboxes=iboxes,
    )
    hmf_logM = np.asarray(hmf_grid["log10M_bin_centre"])  # (K_hmf,)
    dndlog10M = np.asarray(hmf_grid["dndlog10M"])         # (1,1,1,B,K_hmf)
    dn_mean = np.nanmean(dndlog10M[0, 0, 0], axis=0)      # (K_hmf,)

    # Log–log interp onto our logM grid (linear in logM, log in dn).
    log_dn = np.log(np.maximum(dn_mean, 1e-30))
    log_dn_out = np.interp(logM, hmf_logM, log_dn)
    dn_dlogM = np.exp(log_dn_out)

    return {
        "logM": logM,
        "dn_dlogM": dn_dlogM,
        "r": r_centers,
        "xi_hh": cube,
    }
