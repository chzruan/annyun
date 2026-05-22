"""Mock-vs-theory consistency pipeline.

Depends on halocat (catalogue + property loaders) and pycorr (2PCF
measurement). Import lazily so `import annyun.populate` does not pull
these in.
"""

import numpy as np

from .halo_model import HaloModel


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


def _measure_xi_gg_pycorr(positions, box_size, r_edges):
    """Run pycorr to measure ξ(s) in a periodic box."""
    from pycorr import TwoPointCorrelationFunction

    x = positions["x"]
    y = positions["y"]
    z = positions["z"]
    tpcf = TwoPointCorrelationFunction(
        "s", (r_edges,),
        data_positions1=[x, y, z],
        boxsize=box_size,
        position_type="xyz",
    )
    sepavg = tpcf.sepavg(axis=0)
    return sepavg, tpcf.corr


def _interp_log_log(x_out, x_in, y_in):
    """Linear-in-log-x interpolation (allows negative y values; uses np.interp)."""
    return np.interp(np.log(x_out), np.log(x_in), y_in)


def run_consistency(
    gravity="LCDM",
    redshift=0.25,
    imodel=0,
    iboxes=range(1, 11),
    hod=None,
    profile=None,
    r_edges_pycorr=None,
    seed=0,
):
    """Compare mock ξ_gg from populate_hod against annyun's theory ξ_gg.

    Parameters
    ----------
    hod, profile : required annyun instances.
    r_edges_pycorr : optional (N_r+1,) array of pycorr bin edges.
        Default: log-spaced 0.1..63 Mpc/h with 33 edges.

    Returns
    -------
    dict with:
      'r'             : (N_r,)       — annyun's r grid; mock interpolated onto it
      'theory_xi_gg'  : (N_r,)
      'mock_xi_gg'    : (N_box, N_r)
      'mock_mean'     : (N_r,)
      'mock_sem'      : (N_r,)
      'pass_mask'     : (N_r,) bool — |mean − theory| < 2·sem
    """
    from halocat import config as hc_config
    from halocat.io import read_halo_hdf5

    from .populate import populate_hod

    iboxes = list(iboxes)

    if hod is None or profile is None:
        raise ValueError("hod and profile are required")

    if r_edges_pycorr is None:
        r_edges_pycorr = np.logspace(-1, np.log10(63.0), 33)

    cosmo = _fiducial_cosmo(gravity=gravity, imodel=imodel)

    # --- Theory ---
    ingr = annyun_ingredients_from_halocat(
        gravity=gravity, redshift=redshift, imodel=imodel, iboxes=iboxes,
    )
    hm = HaloModel(
        cosmo=cosmo, z=redshift, profile=profile,
        logM=ingr["logM"], dn_dlogM=ingr["dn_dlogM"],
        r=ingr["r"], xi_hh=ingr["xi_hh"],
    )
    theory_res = hm.galaxy_clustering(hod)
    theory_xi = theory_res.xi_gg
    r_out = hm.r

    # --- Mock loop ---
    box_size = float(hc_config.BOX_SIZE)
    logM_floor = float(ingr["logM"].min() - 0.5 * np.diff(ingr["logM"])[0])

    n_box = len(iboxes)
    n_r = r_out.size
    mock_xi = np.zeros((n_box, n_r))
    for b, ibox in enumerate(iboxes):
        path = f"{hc_config.get_output_dir(gravity, redshift, imodel, ibox)}/halo.hdf5"
        data = read_halo_hdf5(path)
        mass = np.asarray(data[hc_config.MASS_COLUMN])
        sel = mass >= 10.0 ** logM_floor
        halos = {
            "x": np.asarray(data["x"])[sel],
            "y": np.asarray(data["y"])[sel],
            "z": np.asarray(data["z"])[sel],
            "Mtot": mass[sel],
        }
        rng = np.random.default_rng(seed + ibox)
        gals = populate_hod(
            halos, hod, profile, cosmo, z=redshift,
            box_size=box_size, rng=rng,
        )
        if gals["x"].size < 2:
            raise RuntimeError(f"ibox={ibox}: too few galaxies ({gals['x'].size})")
        sep_pycorr, xi_pycorr = _measure_xi_gg_pycorr(
            gals, box_size, r_edges_pycorr,
        )
        mock_xi[b] = _interp_log_log(r_out, sep_pycorr, xi_pycorr)

    mock_mean = mock_xi.mean(axis=0)
    if n_box > 1:
        mock_sem = mock_xi.std(axis=0, ddof=1) / np.sqrt(n_box)
    else:
        mock_sem = np.full_like(mock_mean, np.inf)
    pass_mask = np.abs(mock_mean - theory_xi) < 2.0 * mock_sem

    return {
        "r": r_out,
        "theory_xi_gg": theory_xi,
        "mock_xi_gg": mock_xi,
        "mock_mean": mock_mean,
        "mock_sem": mock_sem,
        "pass_mask": pass_mask,
    }
